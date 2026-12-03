# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Fast GPU inference for HTDemucs models (opt-in).

    from demucs.fast import apply_model_fast
    out = apply_model_fast(model, mix, device='cuda')        # same arguments as apply_model

All segments of a track are batched through a CUDA-graph replay of the HTDemucs forward, with
custom Triton kernels in FP16 (default) or the model's FP32 arithmetic (`precision='fp32'`).
Unsupported models or devices fall back to `demucs.apply.apply_model` with a warning.
Triton is only imported when the fast path actually runs. See docs/fast.md.
"""
from .apply import FastPathWarning, apply_model_fast, empty_cache, footprint_gib
from .support import check_device, check_model

__all__ = ['apply_model_fast', 'empty_cache', 'footprint_gib', 'FastPathWarning',
           'check_device', 'check_model']
