# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""GroupNorm(1, C) over a whole sample, for the transformer's norm_out (MyGroupNorm on (B, N, C)
tokens).

PyTorch's group_norm runs one thread block per (sample, group): with one group that is one block
for 1.4-2.8 M elements per sample, which is slow. Here pass 1 computes per-tile (count, mean, M2)
in FP32 over many blocks, pass 2 combines them per sample (Chan's parallel formula) and normalises
with the per-channel affine, writing the output dtype. Statistics are always FP32.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gn_stats(X, P, NC, BLK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1)
    nt = tl.num_programs(1)
    offs = t * BLK + tl.arange(0, BLK)
    m = offs < NC
    x = tl.load(X + b * NC + offs, mask=m, other=0.0).to(tl.float32)
    cnt = tl.sum(m.to(tl.float32), 0)
    mean = tl.sum(x, 0) / tl.maximum(cnt, 1.0)
    d = tl.where(m, x - mean, 0.0)
    m2 = tl.sum(d * d, 0)
    base = (b * nt + t) * 3
    tl.store(P + base, cnt)
    tl.store(P + base + 1, mean)
    tl.store(P + base + 2, m2)


@triton.jit
def _gn_apply(X, Y, P, W, Bb, NC, C, NT, eps, BLK: tl.constexpr, NTP: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1)
    # combine all tiles of this sample: every program redoes it (NT is small)
    i = tl.arange(0, NTP)
    im = i < NT
    pb = P + b * NT * 3
    cnt = tl.load(pb + i * 3, mask=im, other=0.0)
    mu = tl.load(pb + i * 3 + 1, mask=im, other=0.0)
    m2 = tl.load(pb + i * 3 + 2, mask=im, other=0.0)
    n = tl.sum(cnt, 0)
    mean = tl.sum(cnt * mu, 0) / n
    dm = mu - mean
    var = (tl.sum(m2, 0) + tl.sum(cnt * dm * dm, 0)) / n
    rstd = 1.0 / tl.sqrt(var + eps)
    offs = t * BLK + tl.arange(0, BLK)
    m = offs < NC
    x = tl.load(X + b * NC + offs, mask=m, other=0.0).to(tl.float32)
    c = offs % C
    w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
    bb = tl.load(Bb + c, mask=m, other=0.0).to(tl.float32)
    y = (x - mean) * rstd * w + bb
    tl.store(Y + b * NC + offs, y.to(Y.dtype.element_ty), mask=m)


def group_norm1_tokens(x, weight, bias, eps, out_dtype=None):
    """x (B, N, C) contiguous -> GroupNorm(1, C) with per-channel affine, same layout."""
    assert x.is_contiguous()
    B, N, C = x.shape
    NC = N * C
    BLK = 8192
    NT = triton.cdiv(NC, BLK)
    P = torch.empty(B, NT, 3, device=x.device, dtype=torch.float32)
    y = torch.empty(B, N, C, device=x.device, dtype=out_dtype or x.dtype)
    _gn_stats[(B, NT)](x, P, NC, BLK=BLK, num_warps=8)
    _gn_apply[(B, NT)](x, y, P, weight, bias, NC, C, NT, eps, BLK=BLK,
                       NTP=triton.next_power_of_2(NT), num_warps=8)
    return y
