# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""Triton flash attention (forward, non-causal, no mask) with an optional FP16 accumulator for the
two tensor-core products (QK^T and PV), which run at twice the FP32-accumulation rate on consumer
Ampere cards. Softmax statistics (running max and sum) and the output accumulator across key
blocks stay FP32.

q (B, H, Nq, D), k/v (B, H, Nk, D), FP16, any strides with unit stride on D. A head dimension that
is not a power of two (48 for htdemucs_6s) is padded to the next one inside the kernel (masked
loads, zeros do not change the dot products).
"""
import torch
import triton
import triton.language as tl

from .conv import _AUTOTUNE_KW


@triton.autotune(configs=[triton.Config({'BM': bm, 'BN': bn}, num_stages=s, num_warps=w)
                          for bm, bn, s, w in [(128, 64, 3, 4), (128, 64, 4, 8), (64, 64, 4, 4),
                                               (128, 128, 3, 8), (64, 128, 3, 4),
                                               (128, 32, 4, 4)]],
                 key=['Nq', 'Nk', 'D', 'DP', 'ACC16'], **_AUTOTUNE_KW)
@triton.jit
def _attn_fwd(Q, K, V, Out, sm_scale, Nq, Nk, H, D, sqb, sqh, sqn, skb, skh, skn, svb, svh, svn,
              sob, soh, son, DP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              ACC16: tl.constexpr):
    pid_m = tl.program_id(0)
    zz = tl.program_id(1)
    b = (zz // H).to(tl.int64)
    h = (zz % H).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, DP)
    dm = offs_d < D
    qm = offs_m < Nq
    Q += b * sqb + h * sqh
    K += b * skb + h * skh
    V += b * svb + h * svh
    Out += b * sob + h * soh
    q = tl.load(Q + offs_m[:, None] * sqn + offs_d[None, :], mask=qm[:, None] & dm[None, :],
                other=0.0)
    m_i = tl.full((BM,), float('-inf'), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DP), tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    for start in range(0, Nk, BN):
        offs_n = start + tl.arange(0, BN)
        nm = offs_n < Nk
        k = tl.load(K + offs_n[None, :] * skn + offs_d[:, None], mask=nm[None, :] & dm[:, None],
                    other=0.0)
        if ACC16:
            qk = tl.dot(q, k, out_dtype=tl.float16).to(tl.float32)
        else:
            qk = tl.dot(q, k)
        qk = tl.where(nm[None, :], qk * qk_scale, float('-inf'))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + offs_n[:, None] * svn + offs_d[None, :], mask=nm[:, None] & dm[None, :],
                    other=0.0)
        if ACC16:
            acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
        else:
            acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_ij
    acc = acc / l_i[:, None]
    tl.store(Out + offs_m[:, None] * son + offs_d[None, :], acc.to(tl.float16),
             mask=qm[:, None] & dm[None, :])


def attention(q, k, v, acc16=True, out=None):
    """q (B, H, Nq, D), k/v (B, H, Nk, D) fp16, any strides with unit stride on D
    -> (B, H, Nq, D) fp16 = softmax(q k^T / sqrt(D)) v. `out` may be a strided (B, H, Nq, D)
    view."""
    B, H, Nq, D = q.shape
    Nk = k.shape[-2]
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    DP = max(16, triton.next_power_of_2(D))
    o = out if out is not None else torch.empty(B, H, Nq, D, device=q.device,
                                                dtype=torch.float16)

    def grid(META):
        return (triton.cdiv(Nq, META['BM']), B * H)

    _attn_fwd[grid](q, k, v, o, D ** -0.5, Nq, Nk, H, D, q.stride(0), q.stride(1), q.stride(2),
                    k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                    o.stride(0), o.stride(1), o.stride(2), DP=DP, ACC16=acc16)
    return o
