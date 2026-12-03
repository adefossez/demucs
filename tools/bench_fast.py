# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Speed, memory and fidelity of the fast inference path (`demucs.fast`) against
`demucs.apply.apply_model` at its defaults. Used for the tables in docs/fast.md.

    # speed: the audio file is repeated up to --minutes of audio
    python -m tools.bench_fast speed test.mp3 --minutes 60
    # fidelity: estimates of the fast path vs apply_model with the same random shift, next to
    # apply_model with another seed
    python -m tools.bench_fast fidelity test.mp3 other.wav
    # MUSDB (musdbconvert layout, e.g. the 7-s previews of `make tests/musdb`): the same, plus
    # SDR of the vocals against the ground truth
    python -m tools.bench_fast musdb tests/musdb
    # GPU memory by batch size (one subprocess per configuration)
    python -m tools.bench_fast memory

Inputs are normalised as `demucs.api.Separator` does. Fast-path options: --precision, -n.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from demucs.apply import BagOfModels, apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model


def load_audio(path: Path, model) -> torch.Tensor:
    import sphn
    data, sr = sphn.read(str(path))
    return convert_audio(torch.from_numpy(data), int(sr), model.samplerate, model.audio_channels)


def normalize(wav: torch.Tensor) -> torch.Tensor:
    ref = wav.mean(0)
    return (wav - ref.mean()) / (ref.std() + 1e-8)


def sdr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-7) -> float:
    """SDR in dB as `demucs.evaluate.new_sdr` (the MDX challenge definition)."""
    ref, est = ref.double(), est.double()
    return float(10 * torch.log10((eps + ref.pow(2).sum()) / (eps + (ref - est).pow(2).sum())))


def separate(model, mix, mode: str, seed: int, **kwargs) -> torch.Tensor:
    import random
    random.seed(seed)
    if mode == 'ref':
        return apply_model(model, mix, device='cuda', **kwargs)
    from demucs.fast import apply_model_fast
    return apply_model_fast(model, mix, device='cuda', precision=mode, **kwargs)


def environment() -> str:
    import triton  # type: ignore
    p = torch.cuda.get_device_properties(0)
    return (f"{p.name}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
            f"Triton {triton.__version__}")


def cmd_speed(args):
    model = get_model(args.name).eval()
    wav = normalize(load_audio(args.audio[0], model))
    reps = max(1, int(args.minutes * 60 * model.samplerate) // wav.shape[-1] + 1)
    mix = wav.repeat(1, reps)[None, :, :int(args.minutes * 60 * model.samplerate)].contiguous()
    seconds = mix.shape[-1] / model.samplerate
    print(f"# {environment()}; {args.name}, {seconds:.0f} s of audio, input and output on CPU")
    print("| path | s per audio hour | x real time | speed-up | peak memory reserved by PyTorch "
          "(GiB) | first call, on 2 min (s) |")
    print("|---|---:|---:|---:|---:|---:|")
    base = None
    for mode in ['ref'] + args.precision:
        from demucs.fast import empty_cache
        empty_cache()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        # warm-up: kernel loading (or compilation), autotuning, capture of the CUDA graphs
        # (2 min of audio is enough segments for the largest batch)
        separate(model, mix[..., :120 * model.samplerate], mode, 0)
        torch.cuda.synchronize()
        first = time.perf_counter() - begin
        times = []
        for _ in range(args.repeat):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            separate(model, mix, mode, 0)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - begin)
        t = min(times)
        base = base or t
        peak = torch.cuda.max_memory_reserved() / 2**30
        name = 'apply_model' if mode == 'ref' else f'apply_model_fast {mode}'
        print(f"| {name} | {t * 3600 / seconds:.2f} | {seconds / t:.0f} | {base / t:.1f}x | "
              f"{peak:.2f} | {first:.1f} |", flush=True)


def _fidelity_rows(model, tracks, precisions, truth=None):
    """tracks: list of (name, normalised mix (C, T)). Returns per-track SDRs (dict of lists)."""
    vocals = model.sources.index('vocals')
    res: dict = {}
    for i, (name, mix) in enumerate(tracks):
        ref_a = separate(model, mix[None], 'ref', 1000 + i)[0]
        ref_b = separate(model, mix[None], 'ref', 2000 + i)[0]
        row = {'ref seed B': sdr(ref_a[vocals], ref_b[vocals])}
        outs = {'ref': ref_a, 'ref seed B': ref_b}
        for prec in precisions:
            outs[prec] = separate(model, mix[None], prec, 1000 + i)[0]
            row[prec] = sdr(ref_a[vocals], outs[prec][vocals])
        if truth is not None:
            gt = truth[i]
            for key, out in outs.items():
                row[f'truth {key}'] = sdr(gt, out[vocals])
        for key, value in row.items():
            res.setdefault(key, []).append(value)
    return res


def _print_fidelity(res, precisions, n, label):
    print(f"\n{label} ({n} tracks): vocal SDR against apply_model with seed A, dB. 'Closer than "
          "seed B': tracks where the estimate is at least as close to apply_model (seed A) as "
          "apply_model with seed B is")
    print("| compared with apply_model (seed A) | median | mean | worst | closer than seed B |")
    print("|---|---:|---:|---:|---:|")
    floor = res['ref seed B']
    for key in ['ref seed B'] + precisions:
        v = res[key]
        name = 'apply_model, seed B' if key == 'ref seed B' else f'apply_model_fast {key}'
        closer = '' if key == 'ref seed B' else \
            f"{sum(a >= b for a, b in zip(v, floor))}/{len(v)}"
        print(f"| {name} | {statistics.median(v):.1f} | {statistics.mean(v):.1f} | "
              f"{min(v):.1f} | {closer} |")
    if 'truth ref' in res:
        print(f"\n{label} ({n} tracks): vocal SDR against the ground truth, dB")
        print("| path | mean | median |")
        print("|---|---:|---:|")
        for key in ['ref', 'ref seed B'] + precisions:
            v = res[f'truth {key}']
            name = {'ref': 'apply_model, seed A', 'ref seed B': 'apply_model, seed B'}.get(
                key, f'apply_model_fast {key}')
            print(f"| {name} | {statistics.mean(v):.3f} | {statistics.median(v):.3f} |")


def cmd_fidelity(args):
    model = get_model(args.name).eval()
    print(f"# {environment()}; {args.name}")
    tracks = [(p.name, normalize(load_audio(p, model))) for p in args.audio]
    res = _fidelity_rows(model, tracks, args.precision)
    for i, (name, _) in enumerate(tracks):
        print(f"{name}: " + ", ".join(f"{k} {v[i]:.1f} dB" for k, v in res.items()))
    _print_fidelity(res, args.precision, len(tracks), 'all')


def cmd_musdb(args):
    model = get_model(args.name).eval()
    print(f"# {environment()}; {args.name}")
    folders = sorted(p.parent for p in Path(args.audio[0]).glob('**/mixture.wav'))
    tracks, truth, subsets = [], [], []
    for folder in folders:
        mix = load_audio(folder / 'mixture.wav', model)
        vocals = load_audio(folder / 'vocals.wav', model)
        ref = mix.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        tracks.append((folder.name, (mix - mean) / std))
        truth.append((vocals - mean) / std)  # SDR is scale invariant only jointly: same scaling
        subsets.append(folder.parent.name)
    res = _fidelity_rows(model, tracks, args.precision, truth)
    if args.json:
        Path(args.json).write_text(json.dumps({'tracks': [t[0] for t in tracks],
                                               'subsets': subsets, 'sdr': res}))
    _print_fidelity(res, args.precision, len(tracks), 'all')
    for subset in sorted(set(subsets)):
        idx = [i for i, s in enumerate(subsets) if s == subset]
        if len(idx) < len(subsets):
            _print_fidelity({k: [v[i] for i in idx] for k, v in res.items()}, args.precision,
                            len(idx), subset)


def cmd_memory(args):
    print(f"# {environment()}; {args.name}, {args.seconds:.0f} s of audio on the CPU")
    print("| precision | batch | peak reserved by PyTorch (GiB) | outside PyTorch (GiB) | "
          "predicted (GiB) |")
    print("|---|---:|---:|---:|---:|")
    for prec in args.precision:
        for batch in args.batch:
            out = subprocess.run([sys.executable, '-m', 'tools.bench_fast', '_memory_one',
                                  args.name, prec, str(batch), str(args.seconds)],
                                 capture_output=True, text=True, check=True).stdout
            r = json.loads(out.strip().splitlines()[-1])
            print(f"| {prec} | {batch} | {r['reserved']:.2f} | {r['outside']:.2f} | "
                  f"{r['predicted']:.2f} |", flush=True)


def cmd_memory_one(name, prec, batch, seconds):
    from demucs.fast import apply_model_fast, footprint_gib
    torch.zeros(1, device='cuda')
    torch.backends.cuda.matmul.allow_tf32  # initialise the CUDA context and cuBLAS lazily below
    free0, _ = torch.cuda.mem_get_info()
    res0 = torch.cuda.memory_reserved()
    model = get_model(name).eval()
    models = model.models if isinstance(model, BagOfModels) else [model]
    torch.manual_seed(0)
    mix = torch.randn(1, model.audio_channels, int(seconds * model.samplerate))
    apply_model_fast(model, mix, device='cuda', precision=prec, batch_size=batch)
    torch.cuda.synchronize()
    free1, _ = torch.cuda.mem_get_info()
    reserved = torch.cuda.max_memory_reserved() - res0
    outside = (free0 - free1) - (torch.cuda.memory_reserved() - res0)
    print(json.dumps({'reserved': reserved / 2**30, 'outside': outside / 2**30,
                      'predicted': footprint_gib(models, prec, batch)}))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_memory_one':
        name, prec, batch, seconds = sys.argv[2:6]
        cmd_memory_one(name, prec, int(batch), float(seconds))
        return
    parser = argparse.ArgumentParser("tools.bench_fast", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['speed', 'fidelity', 'musdb', 'memory'])
    parser.add_argument('audio', nargs='*', type=Path,
                        help='audio files (speed: one file; musdb: the dataset folder)')
    parser.add_argument('-n', '--name', default='htdemucs', help='pretrained model')
    parser.add_argument('--precision', nargs='+', default=['fp16', 'fp32'],
                        choices=['fp16', 'fp32'])
    parser.add_argument('--minutes', type=float, default=60., help='speed: input length')
    parser.add_argument('--repeat', type=int, default=2, help='speed: timed runs (best kept)')
    parser.add_argument('--seconds', type=float, default=120., help='memory: input length')
    parser.add_argument('--batch', type=int, nargs='+', default=[1, 2, 4, 8, 16],
                        help='memory: batch sizes')
    parser.add_argument('--json', help='musdb: also write the per-track SDRs to this file')
    args = parser.parse_args()
    if args.command in ('speed', 'fidelity', 'musdb') and not args.audio:
        parser.error(f"{args.command} needs audio")
    {'speed': cmd_speed, 'fidelity': cmd_fidelity, 'musdb': cmd_musdb,
     'memory': cmd_memory}[args.command](args)


if __name__ == '__main__':
    main()
