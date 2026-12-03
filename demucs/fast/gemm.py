# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""Triton GEMM for FP16 inputs with a selectable accumulator (FP16, which runs at twice the FP32
accumulation rate on consumer Ampere tensor cores, or FP32), bias and an optional GELU or
LayerScale-residual epilogue: y = act(x @ w.T + b), x (M, K), w (N, K), y (M, N), all FP16.

cuBLAS as called by PyTorch always accumulates FP16 products in FP32.
"""
import torch
import triton
import triton.language as tl

from .conv import _AUTOTUNE_KW


def _configs():
    out = []
    for bm, bn, bk, s, w in [(128, 256, 32, 3, 8), (256, 128, 32, 3, 8), (128, 128, 32, 4, 4),
                             (128, 128, 64, 3, 4), (128, 128, 32, 4, 8), (64, 128, 32, 4, 4),
                             (128, 64, 32, 4, 4), (64, 64, 32, 5, 4)]:
        out.append(triton.Config({'BM': bm, 'BN': bn, 'BK': bk, 'GROUP': 8}, num_stages=s,
                                 num_warps=w))
    return out


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.autotune(configs=_configs(), key=['M', 'N', 'K', 'ACC16', 'ACT'], **_AUTOTUNE_KW)
@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, y_ptr, r_ptr, s_ptr, M, N, K, sxm, sxk, swn, swk, sym, syn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
                   ACC16: tl.constexpr, ACT: tl.constexpr, HAS_B: tl.constexpr,
                   HAS_RES: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP * npn
    gid = pid // width
    first = gid * GROUP
    gs = min(npm - first, GROUP)
    pm = first + (pid % gs)
    pn = (pid % width) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xm = rm < M
    wn = rn < N
    xp = x_ptr + rm[:, None].to(tl.int64) * sxm + rk[None, :] * sxk
    wp = w_ptr + rk[:, None] * swk + rn[None, :].to(tl.int64) * swn
    if ACC16:
        acc = tl.zeros((BM, BN), dtype=tl.float16)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        km = (k * BK + rk) < K
        a = tl.load(xp, mask=xm[:, None] & km[None, :], other=0.0)
        b = tl.load(wp, mask=km[:, None] & wn[None, :], other=0.0)
        if ACC16:
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
        else:
            acc = tl.dot(a, b, acc)
        xp += BK * sxk
        wp += BK * swk
    out = acc.to(tl.float32)
    if HAS_B:
        out += tl.load(b_ptr + rn, mask=wn, other=0.0).to(tl.float32)[None, :]
    if ACT == 1:
        out = _gelu(out)
    yp = y_ptr + rm[:, None].to(tl.int64) * sym + rn[None, :] * syn
    if HAS_RES:  # y = res + scale * out (transformer residual with LayerScale), res laid out like y
        sc = tl.load(s_ptr + rn, mask=wn, other=0.0).to(tl.float32)
        res = tl.load(r_ptr + rm[:, None].to(tl.int64) * sym + rn[None, :] * syn,
                      mask=xm[:, None] & wn[None, :], other=0.0).to(tl.float32)
        out = res + sc[None, :] * out
    tl.store(yp, out.to(tl.float16), mask=xm[:, None] & wn[None, :])


def linear(x, w, b=None, acc16=True, gelu=False, res=None, scale=None):
    """x (..., K) fp16, w (N, K) fp16, b (N,) -> (..., N) fp16. With res (..., N) and scale (N,):
    res + scale * (x @ w.T + b), fused in the epilogue."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    M, K = x2.shape
    N = w.shape[0]
    y = torch.empty(M, N, device=x.device, dtype=torch.float16)
    r2 = res.reshape(M, N).contiguous() if res is not None else y

    def grid(META):
        return (triton.cdiv(M, META['BM']) * triton.cdiv(N, META['BN']),)

    _linear_kernel[grid](x2, w, b if b is not None else w, y, r2, scale if scale is not None else w,
                         M, N, K, x2.stride(0), x2.stride(1),
                         w.stride(0), w.stride(1), y.stride(0), y.stride(1),
                         ACC16=acc16, ACT=1 if gelu else 0, HAS_B=b is not None,
                         HAS_RES=res is not None)
    return y.view(*shp[:-1], N)
