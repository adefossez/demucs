# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the fast inference path (`demucs.fast`, see docs/fast.md).

    python -m unittest tools.test_fast

CPU tests: the segment plan, shifts, overlap-add, bag weighting, callbacks and use of Python's
`random` module of `apply_model_fast` are checked against `demucs.apply.apply_model` with small
random HTDemucs models (no download), and so is the fallback.

GPU tests (skipped without a CUDA GPU and Triton): the fast kernels are compared with
`apply_model` on the pretrained models (downloaded on first use) and test.mp3, by SDR with the
same random shifts. The first run compiles and autotunes the kernels (several minutes); the
results are cached in Triton's cache directory (TRITON_CACHE_DIR).
"""

import importlib.util
import random
import unittest
import warnings
from pathlib import Path

import torch

from demucs.apply import BagOfModels, apply_model
from demucs.fast import FastPathWarning, apply_model_fast, check_model
from demucs.fast.apply import _apply, _segments_per_pass
from demucs.fast.split import plan
from demucs.hdemucs import HDemucs
from demucs.htdemucs import HTDemucs

ROOT = Path(__file__).resolve().parent.parent
SR = 44100


def tiny_htdemucs(seed: int, nsrc: int = 4, segment: float = 1.) -> HTDemucs:
    torch.manual_seed(seed)
    model = HTDemucs([f"s{k}" for k in range(nsrc)], channels=8, t_layers=2, dconv_mode=3,
                     segment=segment)
    model.eval()
    return model


def run_both(fast_fn, model, mix, seed=0, **kwargs):
    """(apply_model output, fast output, callbacks of each, whether the random state matches)."""
    calls_ref: list = []
    calls_fast: list = []
    random.seed(seed)
    ref = apply_model(model, mix, callback=calls_ref.append, **kwargs)
    state = random.getstate()
    random.seed(seed)
    out = fast_fn(model, mix, callback=calls_fast.append, **kwargs)
    return ref, out, calls_ref, calls_fast, random.getstate() == state


def cpu_fast(model, mix, shifts=1, split=True, overlap=0.25, transition_power=1., segment=None,
             callback=None, batch=3, device='cpu'):
    """The loops of apply_model_fast with the PyTorch model as the batched forward."""
    def get_run(sub):
        def run(xb):
            # _apply itself consumes the random draws of the model's forward calls
            state = random.getstate()
            try:
                return sub(xb)
            finally:
                random.setstate(state)
        return run, int(sub.segment * sub.samplerate)
    with torch.no_grad():
        return _apply(model, mix, torch.device(device), batch, get_run, shifts, split, overlap,
                      transition_power, False, segment, callback, None)


def callback_key(d):
    return (d["model_idx_in_bag"], d["shift_idx"], d["segment_offset"], d["state"], d["models"])


class TestPlan(unittest.TestCase):
    """apply_model_fast with the reference forward: the same result as apply_model."""

    def check(self, model, mix, batch=3, tol=1e-4, **kwargs):
        def fast_fn(m, x, **kw):
            return cpu_fast(m, x, batch=batch, **kw)
        ref, out, calls_ref, calls_fast, same_state = run_both(fast_fn, model, mix, **kwargs)
        self.assertEqual(out.shape, ref.shape)
        err = (out - ref).abs().max().item()
        self.assertLessEqual(err, tol * ref.abs().max().item(), f"max error {err}")
        self.assertTrue(same_state, "the random state differs from apply_model's")
        self.assertEqual(sorted(map(callback_key, calls_fast)),
                         sorted(map(callback_key, calls_ref)))

    def test_split_shifts(self):
        model = tiny_htdemucs(0)
        mix = torch.randn(1, 2, int(2.7 * SR) + 13)
        for shifts in (0, 1, 2):
            with self.subTest(shifts=shifts):
                self.check(model, mix, shifts=shifts)

    def test_batch_and_overlap(self):
        model = tiny_htdemucs(1)
        mix = torch.randn(2, 2, int(3.3 * SR) + 1)
        self.check(model, mix, batch=1, shifts=1, overlap=0.5, transition_power=2.)
        self.check(model, mix, batch=4, shifts=2, overlap=0.1)

    def test_segment(self):
        model = tiny_htdemucs(2)
        mix = torch.randn(1, 2, int(2.1 * SR) + 7)
        self.check(model, mix, shifts=1, segment=0.5)

    def test_short(self):
        model = tiny_htdemucs(3)
        for length in (1, 1000, int(0.4 * SR) + 3, SR):
            for split in (True, False):
                with self.subTest(length=length, split=split):
                    mix = torch.randn(1, 2, length)
                    self.check(model, mix, shifts=0 if length > SR // 2 else 1, split=split)

    def test_no_split_too_long(self):
        model = tiny_htdemucs(4)
        mix = torch.randn(1, 2, 2 * SR)
        with self.assertRaises(ValueError):
            apply_model(model, mix, shifts=0, split=False)
        with self.assertRaises(ValueError):
            cpu_fast(model, mix, shifts=0, split=False)

    def test_bag(self):
        models = [tiny_htdemucs(5), tiny_htdemucs(6), tiny_htdemucs(7)]
        mix = torch.randn(1, 2, int(1.9 * SR) + 5)
        one_hot = BagOfModels(models[:2], weights=[[1., 0., 0., 1.], [0., 1., 1., 0.]])
        self.check(one_hot, mix, shifts=1)
        mixed = BagOfModels(models, weights=[[1., 0.5, 0., 2.], [0., 1., 1., 1.],
                                             [1., 1., 0.5, 0.]])
        self.check(mixed, mix, shifts=2)

    def test_six_sources(self):
        model = tiny_htdemucs(8, nsrc=6)
        mix = torch.randn(1, 2, int(1.6 * SR))
        self.check(model, mix, shifts=1)

    def test_plan_offsets(self):
        # segment offsets are the ones apply_model reports to its callback
        segs, crop = plan(10_000, 3000, 0.25, True, 100, 400)
        self.assertEqual([s.offset for s in segs], list(range(0, 10_000 + 400 - 100, 2250)))
        self.assertEqual(crop, 300)

    def test_segments_per_pass(self):
        # the batch size of a call is capped by this bound: it must hold for every shift
        model = tiny_htdemucs(11)
        S = int(model.segment * model.samplerate)
        max_shift = int(.5 * SR)
        for N in (100, S - 1, S, 5 * S + 17):
            for shifts, overlap in ((0, .25), (1, .25), (2, .5)):
                bound = _segments_per_pass([model], N, shifts, True, overlap, None)
                offsets = [None] if not shifts else range(0, max_shift + 1, 7)
                lengths = [len(plan(N, S, overlap, True, off, max_shift)[0]) for off in offsets]
                self.assertEqual(bound, max(lengths))
            self.assertEqual(_segments_per_pass([model], N, 1, False, .25, None), 1)


class TestFallback(unittest.TestCase):

    def test_cpu_fallback(self):
        model = tiny_htdemucs(9)
        mix = torch.randn(1, 2, int(1.5 * SR))

        def fast_fn(m, x, **kw):
            with self.assertWarns(FastPathWarning):
                return apply_model_fast(m, x, device='cpu', **kw)
        ref, out, _, _, same_state = run_both(fast_fn, model, mix, shifts=1)
        self.assertTrue(torch.equal(ref, out))
        self.assertTrue(same_state)

    def test_unsupported_model(self):
        torch.manual_seed(0)
        model = HDemucs(["a", "b"], channels=4, depth=2)
        self.assertIsNotNone(check_model(model))
        self.assertIsNone(check_model(tiny_htdemucs(10)))

    def test_bad_precision(self):
        with self.assertRaises(ValueError):
            apply_model_fast(tiny_htdemucs(11), torch.zeros(1, 2, 100), precision="int8")


def gpu_available() -> bool:
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        return False
    from demucs.fast import check_device
    return check_device(torch.device("cuda")) is None


@unittest.skipUnless(gpu_available(), "needs a CUDA GPU supported by the fast path and Triton")
class TestGPU(unittest.TestCase):
    """The fast kernels against apply_model on the GPU with the same random shifts.

    Metric: SDR of each source estimate against apply_model's, with the reference energy
    floored at 30 dB below the input's, so that near-silent sources (bass and vocals are almost
    absent from test.mp3; there even apply_model on the CPU and on the GPU disagree completely)
    are judged by an error relative to the input instead."""
    MIN_DB = {"fp16": 40., "fp32": 55.}  # lowest seen on an RTX 3090: 44.9 and 70.4 dB
    seen: dict = {}

    @classmethod
    def setUpClass(cls):
        from demucs.api import Separator
        cls.models = {}
        sep = Separator("htdemucs", device="cpu")
        cls.models["htdemucs"] = sep.model
        cls.mix = sep._load_audio(ROOT / "test.mp3")[None].contiguous()  # (1, 2, ~20 s)

    @classmethod
    def tearDownClass(cls):
        for key, value in sorted(cls.seen.items()):
            print(f"{key}: smallest margin {value:.1f} dB")

    def model(self, name):
        if name not in self.models:
            from demucs.pretrained import get_model
            self.models[name] = get_model(name).eval()
        return self.models[name]

    @staticmethod
    def floored_sdr(ref, est, mix):
        """(batch, sources) SDRs of est against ref, reference energy floored at -30 dB of mix."""
        ref, est, mix = ref.double().cpu(), est.double().cpu(), mix.double().cpu()
        floor = 1e-3 * mix.pow(2).sum(dim=(1, 2))[:, None]
        err = (ref - est).pow(2).sum(dim=(2, 3)).clamp(min=1e-30)
        return 10 * torch.log10((ref.pow(2).sum(dim=(2, 3)) + floor) / err)

    def check(self, name, mix, precision, seed_b_margin=None, **kwargs):
        """Compare with apply_model. seed_b_margin: instead of the fixed threshold, require the
        fast path to be that many dB closer to apply_model than apply_model with another seed."""
        model = self.model(name)

        def fast_fn(m, x, **kw):
            return apply_model_fast(m, x, precision=precision, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FastPathWarning)
            ref, out, calls_ref, calls_fast, same_state = run_both(fast_fn, model, mix,
                                                                   device="cuda", **kwargs)
        self.assertTrue(same_state, "the random state differs from apply_model's")
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.device, mix.device)
        self.assertEqual(sorted(map(callback_key, calls_fast)),
                         sorted(map(callback_key, calls_ref)))
        values = self.floored_sdr(ref, out, mix)
        if seed_b_margin is None:
            limit = torch.full_like(values, self.MIN_DB[precision])
        else:
            random.seed(1)
            ref_b = apply_model(model, mix, device="cuda", **kwargs)
            limit = self.floored_sdr(ref, ref_b, mix) + seed_b_margin
        key = f"{self.id().split('.')[-1]} {name} {precision}"
        low = float((values - limit).min())
        self.seen[key] = min(self.seen.get(key, low), low)
        for b in range(values.shape[0]):
            for k, src in enumerate(model.sources):
                self.assertGreater(values[b, k], limit[b, k], f"{key} {src} item {b}")

    def test_htdemucs(self):
        for precision in ("fp16", "fp32"):
            with self.subTest(precision=precision):
                self.check("htdemucs", self.mix, precision, shifts=1)

    def test_shifts_batch_odd_length(self):
        n = 9 * SR + 12345
        mix = torch.cat([self.mix[..., :n], self.mix[..., -n:]])
        self.check("htdemucs", mix, "fp16", shifts=2, overlap=0.3)

    def test_mix_on_gpu(self):
        self.check("htdemucs", self.mix[..., :8 * SR].cuda(), "fp16", shifts=1)

    def test_segment_and_no_split(self):
        self.check("htdemucs", self.mix[..., :12 * SR], "fp16", shifts=1, segment=5)
        self.check("htdemucs", self.mix[..., :5 * SR + 1], "fp16", shifts=1, split=False)

    def test_short(self):
        # shorter than one segment (7.8 s), down to a few milliseconds. Such an input fills a
        # small part of the zero-padded segment and is amplified by the model's input
        # normalisation, which makes every computation of it less precise (apply_model on the
        # CPU and on the GPU disagree too): compare with another random shift instead.
        for n in (2000, SR // 2 + 1, 3 * SR):
            with self.subTest(length=n):
                self.check("htdemucs", self.mix[..., 4 * SR:4 * SR + n], "fp16", shifts=1,
                           seed_b_margin=10.)

    def test_mono_file(self):
        # a mono file is converted to stereo with identical channels, as the CLI does
        mono = self.mix[:, :1, :10 * SR].expand(-1, 2, -1).contiguous()
        self.check("htdemucs", mono, "fp16", shifts=1)

    def test_bag(self):
        self.check("htdemucs_ft", self.mix[..., :10 * SR], "fp16", shifts=1)

    def test_six_sources(self):
        self.check("htdemucs_6s", self.mix[..., :10 * SR], "fp16", shifts=1)
        self.check("htdemucs_6s", self.mix[..., :10 * SR], "fp32", shifts=1)

    def test_vram_cap(self):
        model = self.model("htdemucs")
        with self.assertWarns(FastPathWarning):
            apply_model_fast(model, self.mix[..., :SR], device="cuda", max_vram=0.01)


if __name__ == "__main__":
    unittest.main()
