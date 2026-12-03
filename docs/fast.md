# Fast GPU inference (`--fast`)

`demucs --fast` (or `Separator(fast=True)`, or `demucs.fast.apply_model_fast`) is an opt-in
inference path for the Hybrid Transformer models (`htdemucs`, `htdemucs_ft`, `htdemucs_6s` and
other models of the same architecture) on NVIDIA GPUs. It computes the same thing as the standard
path, `demucs.apply.apply_model`: the same segments, the same random shifts, the same overlap-add
weights and the same weighting of the models of a bag. Only the execution changes, and, with the
default FP16 arithmetic, the rounding. On an RTX 3090, htdemucs separates an hour of audio in
**6.4 s instead of 69 s (10.8x)**, and the stems differ from the standard path's by much less than
two runs of the standard path with different random shifts differ from each other.

Without a CUDA GPU or without Triton, and for every model or option it does not support, it
prints one warning and runs the standard path, so `--fast` never changes what works.

## Usage

```bash
demucs --fast track.mp3                         # FP16 kernels (default)
demucs --fast --fast-precision fp32 track.mp3   # the model's FP32 arithmetic, ~3x slower
demucs --fast --fast-max-vram 4 track.mp3       # use at most 4 GiB of GPU memory
```

All other options (`-n`, `--shifts`, `--overlap`, `--segment`, `--two-stems`, ...) work as
without `--fast`. From Python:

```python
import demucs.api
separator = demucs.api.Separator(model="htdemucs", fast=True)   # fast_precision, fast_max_vram

from demucs.apply import apply_model
from demucs.fast import apply_model_fast
# same arguments and result as apply_model; extra keyword arguments: precision ('fp16' or
# 'fp32'), batch_size (maximum segments per batch) and max_vram (GiB)
sources = apply_model_fast(model, mix, shifts=1, overlap=0.25, device='cuda')
```

`apply_model_fast` consumes Python's `random` module exactly as `apply_model` does, so with the
same `random.seed(...)` both draw the same shifts. Callbacks receive the same dictionaries
(one `start` and one `end` per segment), but per batch of segments. `num_workers` and `pool`
are ignored (everything runs on the GPU). Compiled kernels, CUDA graphs and weight copies are
kept between calls for the next track; `demucs.fast.empty_cache()` frees them.

**Requirements.** An NVIDIA GPU of compute capability 7.5 or higher (Turing or newer) and
[Triton](https://github.com/triton-lang/triton), which PyTorch's Linux wheels install. Nothing
else is added to Demucs' dependencies, and `demucs.fast` does not import Triton until it runs.

**What falls back to the standard path** (with a `demucs.fast.FastPathWarning`): models that are
not made of HTDemucs sub-models (Demucs, HDemucs), HTDemucs variants this does not implement
(Wiener filtering, `cac=False`, other channel counts or FFT sizes, sparse attention, ...), CPU,
MPS and ROCm devices, a missing Triton, a mono input (the CLI and `Separator` convert mono files
to stereo, so this only concerns direct calls), a `segment` longer than the model's, and a
`max_vram` too small for batch 1. If a kernel fails at run time (for instance on a GPU on which
Triton cannot compile it), the call is redone with the standard path and the fast path stays off
for that GPU and precision until the process ends.

## What it does, and why it is faster

Measured on the configuration in [Tested configuration](#tested-configuration).

**1. Batching.** `apply_model` runs one 7.8-second segment at a time. A single segment does not
fill a modern GPU: each of the hundreds of kernels of a forward pass runs on a small tensor, and
the GPU waits for the CPU in between. The fast path cuts the track into exactly the segments
`apply_model` would use and runs them through the model in batches (16 by default, fewer if GPU
memory is short). The overlap-add is streamed: each batch's contribution is normalised by the
exact sum of the overlap weights of every segment that touches it and written to the output as
soon as no later segment can touch it, so neither a padded copy of the track nor a full-length
weight buffer is needed, and the output can stay in host memory (written through pinned buffers
while the GPU computes the next batch).

**2. CUDA graphs.** The forward pass is re-implemented as plain functions over the model's
weights (`demucs/fast/engine.py`) with no host synchronisation, captured once per batch size as a
CUDA graph and replayed: one launch per batch instead of hundreds.

**3. GroupNorm with one group.** HTDemucs normalises with `GroupNorm(1, C)` (in every DConv
residual branch and after every transformer layer). With a single group, PyTorch computes the
statistics of each sample in one thread block, on one of the GPU's streaming multiprocessors.
That one kernel (`RowwiseMomentsCUDAKernel`) takes **47% of the GPU time of `apply_model`**
(505 of 1075 ms of kernel time; all GroupNorm kernels together 49%; htdemucs, 60 s of music,
PyTorch 2.8 profiler). The fast path computes these statistics with many blocks per sample
(per-tile mean and variance combined with Chan's formula) or fuses them into the DConv kernels.

**4. FP16 with FP32 statistics** (`precision='fp16'`, the default). Weights and activations are
stored in FP16 and the tensor-core products take FP16 inputs. Every normalisation statistic
(GroupNorm, LayerNorm, the standardisation of the spectrogram and of the waveform), the softmax
statistics of attention, the FFTs and the overlap-add stay in FP32. FP16 rather than BF16: both
run at the same rate, and FP16's three extra mantissa bits gave about 18 dB more agreement with
the FP32 model in the earlier study (htdemucs' activations stay far from FP16's range limit).
The products in the FP16 kernels also accumulate in FP16, which runs at twice the FP32
accumulation rate on consumer GPUs (GeForce Ampere and Ada); in the earlier study that was worth
1.17x for about 6 dB of agreement (median, vocals), which the fidelity tables below include.

**5. Triton kernels and their fusions** (`demucs/fast/*.py`, FP16 path):

| Kernel | Replaces | What it fuses |
|---|---|---|
| DConv branch (`dconv.py`), 5 launches per layer | ~10 PyTorch kernels and 2 permute copies per layer | conv k=3 + bias, GroupNorm statistics, GELU, 1x1 conv, GroupNorm, GLU, LayerScale, residual add. The 2C-channel tensor is never written to memory; the frequency branch is addressed through strides (no permute). The second GroupNorm's statistics come from the small H x H Gram matrix of the hidden layer instead of a second pass over the 1x1 conv. |
| Implicit-GEMM convolution (`conv.py`) | cuDNN convolution + separate GELU, GLU and skip-add kernels | encoder conv k=8 s=4 + GELU; 1x1 / 3x3 rewrite conv + GLU (both halves in one tile); the decoder's skip add in the prologue. |
| Transposed convolution per phase (`conv.py`) | cuDNN transposed convolution + crop + GELU | the stride-4 transposed conv as 4 interleaved dense GEMMs (no zero insertion), crop and GELU in the epilogue. |
| Flash attention (`attention.py`) | `nn.MultiheadAttention` / SDPA | QK^T, online softmax and PV in one kernel; head dimension 48 (htdemucs_6s) padded to 64 inside the kernel. |
| Linear with epilogue (`gemm.py`) | cuBLAS + bias, GELU, LayerScale and residual kernels | bias, GELU, LayerScale and the residual add in the GEMM epilogue. |
| GroupNorm(1) (`norm.py`) | PyTorch GroupNorm (one block per sample) | many-block statistics and the affine normalisation. |
| STFT glue (`stft.py`) | reflect padding, framing, windowing, standardisation, complex-as-channels permutes, iSTFT fold, envelope division, crop, sum of the two branches | the framing reads the waveform directly (reflect padding folded into the index), cuFFT computes the FFTs, one kernel packs the decoder output into the inverse FFT's input with the de-standardisation, one does window + overlap-add + envelope + crop + time-branch de-standardisation + sum. |

**6. The FP32 option** (`precision='fp32'`) keeps the model's arithmetic: PyTorch convolutions,
linears and attention (cuDNN, cuBLAS, SDPA; TF32 follows PyTorch's flags, as for `apply_model`),
`torch.stft`, plus the DConv and GroupNorm kernels above in IEEE FP32, batched and replayed as
CUDA graphs. Its output agrees with `apply_model`'s to rounding (75 dB, see [Fidelity](#fidelity)).

## First run: compilation and cache

Triton compiles the kernels the first time they run, then measures a few tile configurations
per kernel shape and keeps the fastest (autotuning). Both results are cached on disk in Triton's
cache directory (`~/.triton/cache` unless the `TRITON_CACHE_DIR` or `TRITON_HOME` environment
variable says otherwise); the DConv tuning results go to `demucs_fast_dconv_tune.json` in the
same directory. Later processes load the kernels from there.

| htdemucs | Time |
|---|---:|
| First FP16 call with an empty cache (compilation and autotuning of every kernel) | 387 s |
| First FP32 call after it | 75 s |
| First FP16 call of a later process (loading the kernels, capturing the CUDA graph, separating 2 min of audio) | 1.7 s |
| The same in FP32, after the FP16 call | 2.6 s |
| For comparison: first `apply_model` call of a process on the same 2 min | 3.5 s |

htdemucs and htdemucs_ft share all kernels; htdemucs_6s compiles a few more shapes, and a new
batch size (short inputs use smaller batches) tunes a few more. The cache has to be rebuilt
after a Triton update and for another GPU model; for htdemucs in both precisions it takes about
350 MB.

## Memory

The fast path keeps on the GPU a copy of the weights in the working precision, one CUDA graph
per sub-model and its working memory; the input and the output stay where the caller put them
(the CLI keeps both in host memory). The batch size is the largest of 16, 8, 4, 2 and 1 segments
whose predicted memory (the table below plus 5%, scaled for the number of sources and
sub-models; `demucs.fast.footprint_gib`) fits in 90% of the GPU memory free when the call starts,
or in `max_vram` / `--fast-max-vram` GiB. An input with fewer segments than that uses a smaller
batch.

Peak memory reserved by PyTorch in GiB, measured with `python -m tools.bench_fast memory` (2 min
of audio, one process per cell). Loaded kernels and cuFFT plans add 0.25 GiB (FP16) or 0.05 GiB
(FP32) outside PyTorch's allocator, and the CUDA context comes on top of everything.

| segments per batch | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| htdemucs, FP16 | 0.49 | 0.89 | 1.66 | 3.18 | 5.52 |
| htdemucs, FP32 | 0.91 | 1.58 | 3.11 | 5.53 | 10.15 |
| htdemucs_ft (4 sub-models), FP16 | | | 2.08 | | 6.94 |
| htdemucs_ft, FP32 | | | 3.88 | | 12.42 |
| htdemucs_6s (6 sources), FP16 | | | 1.94 | | 7.06 |
| htdemucs_6s, FP32 | | | 3.76 | | 12.75 |

For comparison, `apply_model` peaks at 0.8 GiB.

## Fidelity

The output of `apply_model` depends on its random shift: two runs with different seeds differ
by about 24 dB (vocal SDR of one against the other). The fast path, given the same seed, is much
closer to `apply_model` than that.

Measured with `python -m tools.bench_fast musdb tests/musdb` on the 144 MUSDB18 7-second
previews (`make tests/musdb`; 50 test and 94 train tracks), htdemucs, one random shift, seed A
= 1000 + track index, seed B = 2000 + track index. SDR = 10 log10(|reference|^2 /
|reference - estimate|^2) over each whole preview, in dB.

Vocal SDR against `apply_model` with seed A (higher means closer):

| | median | mean | worst | closer than seed B |
|---|---:|---:|---:|---:|
| `apply_model`, seed B | 24.3 | 24.4 | -3.3 | |
| fast, FP16 (seed A) | 57.6 | 56.8 | 27.1 | 144/144 |
| fast, FP32 (seed A) | 75.2 | 74.6 | 53.4 | 144/144 |

On every preview the FP16 path is at least 17.9 dB closer to `apply_model` than `apply_model`
with the other seed is (median 32.8 dB). The worst preview, "Motor Tapes - Shore", has no
vocals, so every estimate is compared with near-silence.

Vocal SDR against the MUSDB ground truth (mean / median; the train previews are part of
htdemucs' training data and are listed only to compare the paths):

| | test (50) | train (94) | all (144) |
|---|---:|---:|---:|
| `apply_model`, seed A | 8.369 / 8.768 | 9.447 / 9.237 | 9.073 / 9.055 |
| `apply_model`, seed B | 8.368 / 8.726 | 9.435 / 9.246 | 9.065 / 9.016 |
| fast, FP16 (seed A) | 8.369 / 8.769 | 9.447 / 9.236 | 9.073 / 9.055 |
| fast, FP32 (seed A) | 8.369 / 8.768 | 9.447 / 9.237 | 9.073 / 9.055 |

Per track, FP16 moves the ground-truth SDR by at most 0.015 dB (median 0.0008 dB); changing
the seed of `apply_model` moves it by up to 0.32 dB (median 0.045 dB).

The same comparison on longer inputs (`python -m tools.bench_fast fidelity`), vocal SDR against
`apply_model` with the same seed:

| input | `apply_model`, other seed | fast, FP16 | fast, FP32 |
|---|---:|---:|---:|
| the 144 previews end to end (16 min 20 s) | 23.0 | 57.0 | 74.9 |
| `test.mp3` from this repository (20 s, almost no vocals) | -3.4 | 27.2 | 54.9 |

## Speed

Measured with `python -m tools.bench_fast speed`: the 144 MUSDB previews end to end, repeated up
to one hour (htdemucs) or 10 minutes (the others), input and output in host memory as the CLI
keeps them, best of 2 runs after a warm-up call on 2 minutes. `apply_model` at its defaults
(`shifts=1`, `overlap=0.25`, `split=True`) on the same GPU.

| htdemucs, 1 hour | s per audio hour | x real time | speed-up | peak memory reserved by PyTorch (GiB) |
|---|---:|---:|---:|---:|
| `apply_model` | 69.1 | 52 | 1.0x | 0.79 |
| fast, FP16 | 6.40 | 563 | **10.8x** | 5.78 |
| fast, FP32 | 22.7 | 159 | 3.0x | 10.82 |

| 10 minutes, s per audio hour (speed-up) | `apply_model` | fast, FP16 | fast, FP32 |
|---|---:|---:|---:|
| htdemucs_ft (bag of 4 models) | 274.2 | 23.8 (11.5x) | 94.0 (2.9x) |
| htdemucs_6s | 68.8 | 7.56 (9.1x) | 23.3 (3.0x) |

htdemucs_6s gains less in FP16: its attention head dimension (48) is padded to 64 in the
attention kernel, and its decoder and inverse STFT handle six sources.

End to end with the CLI (`demucs -n htdemucs`, a new process each time, warm kernel cache;
includes start-up, model loading, decoding and writing four WAV stems):

| input | without `--fast` | with `--fast` |
|---|---:|---:|
| the 144 previews end to end (16 min 20 s) | 28.9 s | 13.6 s |
| `test.mp3` (20 s) | 4.9 s | 5.3 s |

For a single short file, start-up dominates and `--fast` adds the kernel loading and graph
capture; the gain shows on long files and when many files are given in one call (the kernels
and graphs are reused from one file to the next).

## Tested configuration

All numbers on this page were measured on one machine: NVIDIA GeForce RTX 3090 (24 GB, power
limit 350 W), driver 570.211.01, CUDA 12.6, PyTorch 2.8.0, Triton 3.4.0, Python 3.10, Linux,
Demucs 4.1.0 with this change. Other GPUs of compute capability 7.5 or higher should work (the
kernels are tuned on the first run for the GPU at hand) but have not been tested. The fidelity
and speed figures labelled "earlier study" come from the development of these kernels on
Demucs 4.0.1 on the same machine.

## Limitations and possible further work

- Only the HTDemucs architecture is implemented, in its pretrained configurations.
- Inputs much shorter than a segment (below about a second) are amplified by the model's input
  normalisation, which makes every implementation of them less precise (`apply_model` on the
  CPU and on the GPU disagree as well). The FP16 path is then less exact than usual, but still
  much closer to `apply_model` than `apply_model` with another random shift.
- Possible further work, measured in the earlier study but not included here: summing the
  accompaniment spectrograms before the inverse STFT for two-stem output (exact, about 3%
  faster); INT8 transformer linears; a smaller segment overlap (an approximation).
