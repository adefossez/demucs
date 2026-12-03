# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`apply_model_fast`: a drop-in replacement for `demucs.apply.apply_model` on CUDA GPUs."""
import functools
import random
import typing as tp
import warnings
import weakref

import torch as th
import tqdm

from ..apply import BagOfModels, Model, TensorChunk, apply_model
from .split import Buffers, Segment, ola_weight, plan, run_pass
from .support import check_device, check_model

PRECISIONS = ('fp16', 'fp32')
BATCH_SIZES = (16, 8, 4, 2, 1)

# Peak GPU memory of the fast path for one htdemucs sub-model (4 sources, 7.8-s segments) by
# batch size, in GiB: weights in the working dtype, the eager warm-up before the capture, the
# CUDA graph's memory pool and the per-call buffers (peak of torch.cuda.memory_reserved).
# Measured with `python -m tools.bench_fast memory` (RTX 3090, torch 2.8, Triton 3.4) plus 5%;
# see docs/fast.md.
_MEM_GIB = {
    'fp16': {1: 0.52, 2: 0.94, 4: 1.75, 8: 3.34, 16: 5.80},
    'fp32': {1: 0.96, 2: 1.66, 4: 3.27, 8: 5.81, 16: 10.66},
}
# Memory outside PyTorch's allocator (loaded kernels, cuFFT plans), GiB.
_EXTRA_GIB = {'fp16': 0.3, 'fp32': 0.1}
# Each source beyond 4 adds this fraction of the above (htdemucs_6s: +28% measured at batch 16).
_PER_SOURCE = 0.15
# Each further sub-model of a bag adds its weights plus this much per segment of the batch: the
# graphs share one memory pool, but each keeps its own buffers (htdemucs_ft), GiB.
_PER_SUBMODEL_SEGMENT = {'fp16': 0.026, 'fp32': 0.04}


class FastPathWarning(UserWarning):
    """Emitted when `apply_model_fast` falls back to `demucs.apply.apply_model`."""


class _KernelFailure(Exception):
    pass


# sub-model -> {(precision, device): (fingerprint, GraphRunner)}; weak keys, so a cached entry
# goes away with its model.
_RUNNERS: 'weakref.WeakKeyDictionary[tp.Any, dict]' = weakref.WeakKeyDictionary()
_BROKEN: tp.Dict[tp.Tuple[str, th.device], str] = {}


def empty_cache():
    """Free the CUDA graphs, weight copies and compiled-kernel state cached by
    `apply_model_fast` (they are otherwise kept for the next call with the same model)."""
    _RUNNERS.clear()
    from .engine import GraphRunner
    GraphRunner._pools.clear()
    if th.cuda.is_available():
        th.cuda.empty_cache()


def _warn(reason: str):
    warnings.warn(f"demucs.fast: {reason}; falling back to the standard apply_model.",
                  FastPathWarning, stacklevel=3)


def _fingerprint(m):
    return (m.segment, tuple((p.data_ptr(), p._version) for p in m.parameters()))


def _runner(m, precision: str, device: th.device, batch: int):
    from .engine import Engine, GraphRunner
    per = _RUNNERS.setdefault(m, {})
    key = (precision, device)
    fp = _fingerprint(m)
    hit = per.get(key)
    if hit is None or hit[0] != fp:
        hit = (fp, GraphRunner(Engine(m, precision == 'fp16', device), batch))
        per[key] = hit
    runner = hit[1]
    if runner.max_batch != batch:
        runner.max_batch = batch
        runner.graphs = {k: v for k, v in runner.graphs.items() if k <= batch}
    return runner


def _prepare(runners, batch: int):
    from .engine import GraphRunner
    GraphRunner.prepare(runners, batch)


def _cached_batch(models, precision, device) -> tp.Optional[int]:
    batches = set()
    for m in models:
        hit = _RUNNERS.get(m, {}).get((precision, device))
        if hit is None or hit[0] != _fingerprint(m):
            return None
        batches.add(hit[1].max_batch)
    return batches.pop() if len(batches) == 1 else None


def _interp(table, b):
    if b in table:
        return table[b]
    ks = sorted(table)
    lo = max([k for k in ks if k <= b], default=ks[0])
    hi = min([k for k in ks if k >= b], default=ks[-1])
    if lo == hi:
        return table[lo] * b / lo
    return table[lo] + (table[hi] - table[lo]) * (b - lo) / (hi - lo)


def _segments_per_pass(models, length: int, shifts: int, split: bool, overlap: float,
                       segment: tp.Optional[float]) -> int:
    """Upper bound of the number of segments in one pass of apply_model over `length` samples."""
    if not split:
        return 1
    n = 1
    for m in models:
        Sg = int((m.segment if segment is None else segment) * m.samplerate)
        stride = max(1, int((1 - overlap) * Sg))
        padded = length + (int(0.5 * m.samplerate) if shifts else 0)
        n = max(n, -(-padded // stride))
    return n


def footprint_gib(models, precision: str, batch: int, out_numel: int = 0) -> float:
    """Predicted GPU memory of an apply_model_fast call (GiB): weights, CUDA graphs and working
    buffers for every sub-model, plus an output of `out_numel` floats if it lives on the GPU."""
    total = _EXTRA_GIB[precision]
    for i, m in enumerate(models):
        # relative to htdemucs: segment length (343980 samples) and number of sources
        scale = (int(m.segment * m.samplerate) / 343980
                 * (1 + _PER_SOURCE * max(0, len(m.sources) - 4)))
        if i == 0:
            total += _interp(_MEM_GIB[precision], batch) * scale
        else:
            nparams = sum(p.numel() for p in m.parameters())
            total += nparams * (2 if precision == 'fp16' else 4) / 2**30
            total += _PER_SUBMODEL_SEGMENT[precision] * batch * scale
    return total + out_numel * 4 / 2**30


def _unsupported(model, mix, device, segment, overlap, transition_power, precision):
    if isinstance(mix, TensorChunk) or not isinstance(mix, th.Tensor):
        return "the input must be a tensor"
    if mix.dim() != 3 or mix.shape[-1] == 0:
        return "the input must have shape (batch, channels, length)"
    if mix.dtype != th.float32:
        return "the input must be float32"
    reason = check_device(device)
    if reason:
        return reason
    if mix.device.type != 'cpu' and mix.device != device:
        return "the input must be on the CPU or on the compute device"
    models = model.models if isinstance(model, BagOfModels) else [model]
    for m in models:
        reason = check_model(m)
        if reason:
            return reason
        if mix.shape[1] != m.audio_channels:
            return "the number of input channels does not match the model"
        if segment is not None and int(segment * m.samplerate) > int(m.segment * m.samplerate):
            return "a segment longer than the model's training segment is not supported"
    if not 0 <= overlap < 1:
        return "overlap must be in [0, 1)"
    if transition_power < 1:
        return "transition_power must be >= 1"
    return _BROKEN.get((precision, device))


def apply_model_fast(model: tp.Union[BagOfModels, Model],
                     mix: th.Tensor,
                     shifts: int = 1, split: bool = True,
                     overlap: float = 0.25, transition_power: float = 1.,
                     progress: bool = False, device=None,
                     num_workers: int = 0, segment: tp.Optional[float] = None,
                     pool=None, lock=None,
                     callback: tp.Optional[tp.Callable[[dict], None]] = None,
                     callback_arg: tp.Optional[dict] = None, *,
                     precision: str = 'fp16',
                     batch_size: tp.Optional[int] = None,
                     max_vram: tp.Optional[float] = None) -> th.Tensor:
    """Same as `demucs.apply.apply_model` (same arguments, same segment plan, shifts, overlap
    weights and bag weighting, same use of Python's `random` module), computed on a CUDA GPU
    with all segments batched through a CUDA-graph replay of the HTDemucs forward.

    Models that are not made of HTDemucs sub-models, devices other than CUDA GPUs, a missing
    Triton install and other unsupported settings fall back to `apply_model`, with a
    `FastPathWarning`. `num_workers` and `pool` are ignored. Callbacks are called for every
    segment like apply_model's, but per batch of segments ("start" before a batch is queued,
    "end" once it is done).

    Extra keyword-only arguments:
        precision: 'fp16' (default) runs FP16 Triton kernels with FP32 statistics; its error
            is smaller than the difference between two runs of apply_model with different
            random shifts. 'fp32' keeps the model's FP32 arithmetic (agreement with apply_model
            to rounding error) and is slower.
        batch_size: maximum number of segments per batch (default: the largest of 16, 8, 4,
            2, 1 that fits in `max_vram`). Inputs with fewer segments use smaller batches.
        max_vram: GPU memory budget in GiB for this call (model copies, CUDA graphs, buffers,
            and the output if `mix` is on the GPU). Default: the memory free on the device.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    kwargs: tp.Dict[str, tp.Any] = dict(
        shifts=shifts, split=split, overlap=overlap, transition_power=transition_power,
        progress=progress, device=device, num_workers=num_workers, segment=segment, pool=pool,
        lock=lock, callback=callback, callback_arg=callback_arg)
    dev = th.device(device) if device is not None else mix.device
    if dev.type == 'cuda' and dev.index is None and th.cuda.is_available():
        dev = th.device('cuda', th.cuda.current_device())
    reason = _unsupported(model, mix, dev, segment, overlap, transition_power, precision)
    models: tp.List[tp.Any] = list(model.models) if isinstance(model, BagOfModels) else [model]
    if reason is None:
        batch = batch_size
        if batch is None and max_vram is None:
            batch = _cached_batch(models, precision, dev)
        if batch is None:
            out_numel = mix.numel() * len(models[0].sources) if mix.is_cuda else 0
            if max_vram is not None:
                budget = float(max_vram)
            else:
                free, _ = th.cuda.mem_get_info(dev)
                cached = th.cuda.memory_reserved(dev) - th.cuda.memory_allocated(dev)
                budget = 0.9 * (free + cached) / 2**30
            fits = [b for b in BATCH_SIZES
                    if footprint_gib(models, precision, b, out_numel) <= budget]
            if fits:
                batch = fits[0]
            elif max_vram is None:
                batch = 1
            else:
                reason = (f"max_vram={max_vram} GiB is too small for the fast path (needs "
                          f"{footprint_gib(models, precision, 1, out_numel):.1f} GiB)")
    if reason is not None:
        _warn(reason)
        return apply_model(model, mix, **kwargs)
    assert batch is not None and batch > 0
    # an input with fewer segments than `batch` runs in smaller batches (a power of two, so that
    # inputs of different lengths share their CUDA graphs)
    nseg = _segments_per_pass(models, mix.shape[-1], shifts, split, overlap, segment)
    call_batch = min(batch, 1 << (nseg - 1).bit_length())

    def guarded(fn, *args):
        try:
            return fn(*args)
        except th.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            raise _KernelFailure() from exc

    state = random.getstate()
    try:
        runners = guarded(lambda: {id(sub): _runner(sub, precision, dev, batch)
                                   for sub in models})
        guarded(_prepare, list(runners.values()), call_batch)

        def get_run(sub):
            runner = runners[id(sub)]
            return functools.partial(guarded, runner), runner.engine.S

        return _apply(model, mix, dev, call_batch, get_run, shifts, split, overlap,
                      transition_power, progress, segment, callback, callback_arg)
    except _KernelFailure as err:
        cause = err.__cause__
        random.setstate(state)
        _BROKEN[(precision, dev)] = f"the fast kernels failed on this GPU ({cause!r})"
        _warn(_BROKEN[(precision, dev)])
        return apply_model(model, mix, **kwargs)


def _apply(model, mix, dev, batch, get_run, shifts, split, overlap, transition_power, progress,
           segment, callback, callback_arg):
    """The loops of apply_model (sub-models, shifts, segments) over batched forwards.
    get_run(sub_model) -> (run, model_length): run maps (b, C, model_length) to
    (b, nsrc, C, model_length) on `dev`."""
    is_bag = isinstance(model, BagOfModels)
    models = list(model.models) if is_bag else [model]
    B, C, N = mix.shape
    weights = model.weights if is_bag else [[1.] * len(models[0].sources)]
    nsrc = len(models[0].sources)
    totals = [0.] * nsrc
    out = th.zeros(B, nsrc, C, N, device=mix.device)
    buffers = Buffers()
    base: tp.Dict[str, tp.Any] = dict(callback_arg or {})
    base.update(model_idx_in_bag=0, shift_idx=0, segment_offset=0)
    if is_bag:
        base['models'] = len(models)
    else:
        base.setdefault('models', 1)

    for model_idx, (sub, w) in enumerate(zip(models, weights)):
        run, S = get_run(sub)
        if segment is None:
            Sg = S
            msg = f"Given length {{}} is longer than training length {S}"
        else:
            Sg = int(segment * sub.samplerate)
            msg = f"Given length {{}} is longer than the segment length {Sg}"
        weight = ola_weight(Sg, transition_power, dev) if split else None
        max_shift = int(0.5 * sub.samplerate)
        stride_s = float(format(int((1 - overlap) * Sg) / sub.samplerate, ".2f"))
        keep = [k for k in range(nsrc) if w[k] != 0]
        for k in range(nsrc):
            totals[k] += w[k]
        for shift_idx in range(max(1, shifts)):
            offset = random.randint(0, max_shift) if shifts else None
            length = N if offset is None else N + max_shift - offset
            segs, crop = plan(N, Sg, overlap, split, offset, max_shift, msg.format(length))
            # HTDemucs.forward draws random.randrange(sin_random_shift + 1) once per call (in
            # its transformer): consume the same draws so later shifts match apply_model's
            for _ in segs:
                random.randrange(sub.crosstransformer.sin_random_shift + 1)
            bar = None
            if progress and split:
                bar = tqdm.tqdm(total=len(segs), unit_scale=stride_s, ncols=120,
                                unit='seconds')
            info = dict(base, model_idx_in_bag=model_idx, shift_idx=shift_idx)

            # apply_model runs each segment once for the whole batch: report a segment as
            # started with the first batch item and as done with the last one
            def on_batch(chunk: tp.List[Segment], state: str, b: int, bar=bar, info=info):
                if (state == 'start' and b > 0) or (state == 'end' and b < B - 1):
                    return
                if bar is not None and state == 'end':
                    bar.update(len(chunk))
                if callback is not None:
                    for sg in chunk:
                        callback(dict(info, segment_offset=sg.offset, state=state))

            scale = [w[k] / shifts if shifts > 1 else w[k] for k in keep]
            try:
                for b in range(B):
                    hook = None
                    if callback is not None or bar is not None:
                        hook = functools.partial(on_batch, b=b)
                    run_pass(run, mix[b], out[b], segs, crop, S, Sg, weight, batch, keep, scale,
                             dev, buffers, hook)
            finally:
                if bar is not None:
                    bar.close()
    if is_bag:
        for k in range(nsrc):
            if totals[k] != 1:
                out[:, k] /= totals[k]
    return out
