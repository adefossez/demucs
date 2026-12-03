# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""Triton implicit-GEMM convolutions for the HTDemucs encoder/decoder layers (FP16 storage,
FP16 or FP32 accumulation), with the surrounding element-wise work fused:

    conv_fwd:  y = act(conv2d(x [+ skip], W, b))     kernel (KH, KW), stride (SH, 1), pad (PH, PW)
               act: none | GELU | GLU (output channels n and n + Cout/2 combined in the epilogue)
    conv_tr:   y = act(conv_transpose2d(x, W, b))[..., crop]   kernel (KH, 1), stride (SH, 1),
               computed per output phase (ho mod SH) as a dense conv with KH/SH taps; the crop
               is fused.

Tensors are 4-D (B, C, H, W) views with any strides (channels-last is the fast layout: the GEMM K
dimension is then contiguous). 1-D time-branch tensors (B, C, T) are passed as (B, C, T, 1) views.
"""
import inspect

import torch
import triton
import triton.language as tl


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


def _cfgs():
    return [triton.Config({'BM': bm, 'BN': bn, 'BK': bk}, num_stages=s, num_warps=w)
            for bm, bn, bk, s, w in [(128, 64, 32, 3, 4), (128, 128, 32, 3, 8), (64, 64, 32, 4, 4),
                                     (128, 32, 32, 4, 4), (64, 128, 32, 3, 4), (256, 64, 32, 3, 8),
                                     (128, 64, 64, 3, 4), (64, 32, 32, 4, 4), (128, 64, 16, 4, 4),
                                     (128, 128, 16, 4, 8), (256, 64, 16, 4, 8)]]


def _bench(kernel_call, quantiles):
    # shorter than Triton's default (25 ms warm-up, 100 ms of repetitions per configuration):
    # the first call autotunes about 40 kernel shapes
    return triton.testing.do_bench(kernel_call, warmup=5, rep=20, quantiles=quantiles)


_AUTOTUNE_KW: dict = {}
_AUTOTUNE_ARGS = inspect.signature(triton.autotune).parameters
if 'do_bench' in _AUTOTUNE_ARGS:
    _AUTOTUNE_KW['do_bench'] = _bench
else:  # older Triton
    _AUTOTUNE_KW.update(warmup=5, rep=20)
if 'cache_results' in _AUTOTUNE_ARGS:
    # persist the autotuning results in Triton's cache directory (Triton >= 3.2)
    _AUTOTUNE_KW['cache_results'] = True


@triton.autotune(configs=_cfgs(), key=['Cin', 'H', 'W', 'Cout', 'Ho', 'Wo', 'KH', 'KW', 'SH', 'ACT',
                                       'ACC16', 'FLAT'], **_AUTOTUNE_KW)
@triton.jit
def _conv_fwd(X, S, Wt, Bias, Y, Cin, H, W, Cout, Ho, Wo,
              sxb, sxc, sxh, sxw, ssb, ssc, ssh, ssw, syb, syc, syh, syw,
              KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, PH: tl.constexpr,
              PW: tl.constexpr, ACT: tl.constexpr, HAS_SKIP: tl.constexpr, ACC16: tl.constexpr,
              W1: tl.constexpr, FLAT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              BK: tl.constexpr):
    """Wt: (KH, KW, Cin, CoutTot) contiguous; CoutTot = Cout (or 2*Cout for GLU).
    FLAT (small Cin, the first layers): the GEMM K axis runs over (kh, kw, c) together (im2col on
    the fly), so a 4-channel input does not waste 7/8 of every K tile."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    pix = pid_m * BM + tl.arange(0, BM)
    pm = pix < Ho * Wo
    if W1:
        ho = pix
        wo = pix * 0
    else:
        ho = pix // Wo
        wo = pix % Wo
    rn = pid_n * BN + tl.arange(0, BN)
    nm = rn < Cout
    if ACT == 2:
        CT = 2 * Cout
    else:
        CT = Cout
    if ACC16:
        acc = tl.zeros((BM, BN), tl.float16)
        acc2 = tl.zeros((BM, BN), tl.float16)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
        acc2 = tl.zeros((BM, BN), tl.float32)
    if FLAT:
        KT = KH * KW * Cin
        for k0 in range(0, KT, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < KT
            tap = rk // Cin
            c = rk % Cin
            hi = ho[:, None] * SH - PH + (tap // KW)[None, :]
            wi = wo[:, None] - PW + (tap % KW)[None, :]
            ok = pm[:, None] & km[None, :] & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
            a = tl.load(X + b * sxb + hi.to(tl.int64) * sxh + wi * sxw + c[None, :] * sxc,
                        mask=ok, other=0.0)
            wrow = Wt + rk.to(tl.int64) * CT
            w = tl.load(wrow[:, None] + rn[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            if ACC16:
                acc = tl.dot(a, w, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, w, acc)
    if not FLAT:
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                hi = ho * SH - PH + kh
                wi = wo - PW + kw
                ok = pm & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
                xrow = X + b * sxb + hi.to(tl.int64) * sxh + wi * sxw
                if HAS_SKIP:
                    srow = S + b * ssb + hi.to(tl.int64) * ssh + wi * ssw
                for c0 in range(0, Cin, BK):
                    rk = c0 + tl.arange(0, BK)
                    km = rk < Cin
                    a = tl.load(xrow[:, None] + rk[None, :] * sxc,
                                mask=ok[:, None] & km[None, :], other=0.0)
                    if HAS_SKIP:
                        a += tl.load(srow[:, None] + rk[None, :] * ssc,
                                     mask=ok[:, None] & km[None, :], other=0.0)
                    wrow = Wt + ((kh * KW + kw) * Cin + rk).to(tl.int64) * CT
                    w = tl.load(wrow[:, None] + rn[None, :], mask=km[:, None] & nm[None, :],
                                other=0.0)
                    if ACC16:
                        acc = tl.dot(a, w, acc, out_dtype=tl.float16)
                    else:
                        acc = tl.dot(a, w, acc)
                    if ACT == 2:
                        w2 = tl.load(wrow[:, None] + (rn + Cout)[None, :],
                                     mask=km[:, None] & nm[None, :], other=0.0)
                        if ACC16:
                            acc2 = tl.dot(a, w2, acc2, out_dtype=tl.float16)
                        else:
                            acc2 = tl.dot(a, w2, acc2)
    out = acc.to(tl.float32) + tl.load(Bias + rn, mask=nm, other=0.0).to(tl.float32)[None, :]
    if ACT == 1:
        out = _gelu(out)
    if ACT == 2:
        g = acc2.to(tl.float32) + tl.load(Bias + rn + Cout, mask=nm,
                                          other=0.0).to(tl.float32)[None, :]
        out = out * tl.sigmoid(g)
    yp = Y + b * syb + ho.to(tl.int64)[:, None] * syh + wo[:, None] * syw + rn[None, :] * syc
    tl.store(yp, out.to(Y.dtype.element_ty), mask=pm[:, None] & nm[None, :])


@triton.autotune(configs=_cfgs(), key=['Cin', 'H', 'W', 'Cout', 'Ho', 'KH', 'SH', 'ACT', 'ACC16'],
                 **_AUTOTUNE_KW)
@triton.jit
def _conv_tr(X, Wt, Bias, Y, Cin, H, W, Cout, Ho, CROP,
             sxb, sxc, sxh, sxw, syb, syc, syh, syw,
             KH: tl.constexpr, SH: tl.constexpr, ACT: tl.constexpr, ACC16: tl.constexpr,
             W1: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Transposed conv along H: full output row hf = SH*q + p gets taps j = 0..KH/SH-1 with kernel
    index p + SH*j from input row q - j. Output row ho = hf - CROP, kept if 0 <= ho < Ho.
    Wt: (SH phases, KH/SH taps, Cin, Cout) contiguous. Grid axis 2 = b * SH + p."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    z = tl.program_id(2)
    b = (z // SH).to(tl.int64)
    p = z % SH
    NT: tl.constexpr = KH // SH
    Q = H + NT - 1                     # number of q values (full output rows per phase)
    pix = pid_m * BM + tl.arange(0, BM)
    if W1:
        q = pix
        wo = pix * 0
        pm = pix < Q
    else:
        q = pix // W
        wo = pix % W
        pm = pix < Q * W
    ho = SH * q + p - CROP
    keep = pm & (ho >= 0) & (ho < Ho)
    rn = pid_n * BN + tl.arange(0, BN)
    nm = rn < Cout
    if ACC16:
        acc = tl.zeros((BM, BN), tl.float16)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    for j in tl.static_range(NT):
        hi = q - j
        ok = keep & (hi >= 0) & (hi < H)
        xrow = X + b * sxb + hi.to(tl.int64) * sxh + wo * sxw
        for c0 in range(0, Cin, BK):
            rk = c0 + tl.arange(0, BK)
            km = rk < Cin
            a = tl.load(xrow[:, None] + rk[None, :] * sxc, mask=ok[:, None] & km[None, :],
                        other=0.0)
            wrow = Wt + ((p * NT + j) * Cin + rk).to(tl.int64) * Cout
            w = tl.load(wrow[:, None] + rn[None, :], mask=km[:, None] & nm[None, :], other=0.0)
            if ACC16:
                acc = tl.dot(a, w, acc, out_dtype=tl.float16)
            else:
                acc = tl.dot(a, w, acc)
    out = acc.to(tl.float32) + tl.load(Bias + rn, mask=nm, other=0.0).to(tl.float32)[None, :]
    if ACT == 1:
        out = _gelu(out)
    yp = Y + b * syb + ho.to(tl.int64)[:, None] * syh + wo[:, None] * syw + rn[None, :] * syc
    tl.store(yp, out.to(Y.dtype.element_ty), mask=keep[:, None] & nm[None, :])


class ConvW:
    """Weights of a Conv2d/Conv1d (or transposed) in the kernel layout and dtype, on `device`."""

    def __init__(self, conv, dtype, device, transposed=False):
        w = conv.weight.detach().to(device)
        if w.dim() == 3:
            w = w[..., None]                       # 1-D conv -> (.., K, 1): the length axis is H
        if transposed:
            cin, cout, kh, kw = w.shape
            sh = conv.stride[0]
            assert kw == 1 and kh % sh == 0
            nt = kh // sh
            # (Cin, Cout, KH) -> (SH phases, NT taps, Cin, Cout) with kernel index p + SH*j
            wk = w[..., 0].permute(2, 0, 1)        # (KH, Cin, Cout)
            self.w = wk.reshape(nt, sh, cin, cout).permute(1, 0, 2, 3).contiguous().to(dtype)
        else:
            cout, cin, kh, kw = w.shape
            self.w = w.permute(2, 3, 1, 0).contiguous().to(dtype)          # (KH, KW, Cin, Cout)
        self.cout = cout
        self.b = conv.bias.detach().to(device=device, dtype=dtype).contiguous()
        self.cin, self.kh, self.kw = cin, kh, kw
        st = conv.stride if isinstance(conv.stride, tuple) else (conv.stride,)
        pd = conv.padding if isinstance(conv.padding, tuple) else (conv.padding,)
        self.sh = st[0]
        self.ph = pd[0]
        self.pw = pd[1] if len(pd) > 1 else 0


def _as4(x):
    return x[..., None] if x.dim() == 3 else x


def _out(B, C, H, W, x, out_dtype, one_d, channels_last):
    if one_d:
        y = torch.empty(B, C, H, device=x.device, dtype=out_dtype or x.dtype)
        return y, y[..., None]
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    y = torch.empty(B, C, H, W, device=x.device, dtype=out_dtype or x.dtype, memory_format=fmt)
    return y, y


def conv_fwd(x, cw: ConvW, act=0, skip=None, acc16=False, out_dtype=None, channels_last=True):
    """x (B, Cin, H, W) or (B, Cin, T). act 0 none, 1 GELU, 2 GLU. Returns the same rank as x."""
    x4 = _as4(x)
    s4 = _as4(skip) if skip is not None else x4
    B, Cin, H, W = x4.shape
    Ho = (H + 2 * cw.ph - cw.kh) // cw.sh + 1
    Wo = W + 2 * cw.pw - cw.kw + 1
    Cout = cw.cout // 2 if act == 2 else cw.cout
    y, y4 = _out(B, Cout, Ho, Wo, x, out_dtype, x.dim() == 3, channels_last)

    def grid(META):
        return (triton.cdiv(Ho * Wo, META['BM']), triton.cdiv(Cout, META['BN']), B)

    _conv_fwd[grid](x4, s4, cw.w, cw.b, y4, Cin, H, W, Cout, Ho, Wo,
                    *x4.stride(), *s4.stride(), *y4.stride(),
                    KH=cw.kh, KW=cw.kw, SH=cw.sh, PH=cw.ph, PW=cw.pw, ACT=act,
                    HAS_SKIP=skip is not None, ACC16=acc16, W1=(Wo == 1),
                    FLAT=(Cin < 32 and act != 2 and skip is None))
    return y


def conv_tr(x, cw: ConvW, act=0, crop=0, length=None, acc16=False, out_dtype=None,
            channels_last=True):
    """Transposed conv along H (or T). Output rows [crop, crop + length) of the full output
    (default: full minus `crop` on both sides). act 0 none, 1 GELU."""
    x4 = _as4(x)
    B, Cin, H, W = x4.shape
    full = (H - 1) * cw.sh + cw.kh
    Ho = length if length is not None else full - 2 * crop
    Cout = cw.cout
    y, y4 = _out(B, Cout, Ho, W, x, out_dtype, x.dim() == 3, channels_last)
    NT = cw.kh // cw.sh
    Q = H + NT - 1

    def grid(META):
        return (triton.cdiv(Q * W, META['BM']), triton.cdiv(Cout, META['BN']), B * cw.sh)

    _conv_tr[grid](x4, cw.w, cw.b, y4, Cin, H, W, Cout, Ho, crop, *x4.stride(), *y4.stride(),
                   KH=cw.kh, SH=cw.sh, ACT=act, ACC16=acc16, W1=(W == 1))
    return y
