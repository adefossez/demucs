# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""Fused STFT glue around the HTDemucs network (same arithmetic as HTDemucs._spec, _ispec, _mask
and the input normalisation).

Input side, reference (per segment of S samples, hop 1024, n_fft 4096):
    reflect pad (1536, 1536 + 1024*ceil(S/1024) - S) -> torch.stft(center=True, reflect,
    normalized) -> drop the last bin and keep frames 2..2+le -> view_as_real -> permute to
    (B, 4, 2048, le) -> (x - mean) / (1e-5 + std)
here: one kernel writes the windowed frames 2..le+1 straight from the unpadded signal (both
reflect pads folded into the index; frames 2..le+1 never reach the second pad), cuFFT rfft
(ortho = normalized), torch.std_mean on the kept bins, one kernel normalises and writes the
encoder input (any layout, any dtype).

Output side, reference:
    x.float() * std + mean -> complex (B, nsrc, 2, 2048, le) -> pad one bin and 2 frames each
    side -> irfft -> window -> overlap-add (fold) -> / window envelope -> crop
    -> + time branch * stdt + meant
here: one kernel denormalises and writes the padded complex spectrum in the layout cuFFT wants,
cuFFT irfft, one kernel does window + overlap-add + envelope + crop + time-branch
denormalisation + sum, writing the (B, nsrc, 2, S) output. The large FP32 intermediates of the
reference (float copy, denormalised copy, permuted copy, two pads, windowed frames) are not
materialised.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _frames(X, Fo, Win, S, sxb, sxc, sxt, NF, NFFT: tl.constexpr, HL: tl.constexpr,
            P1: tl.constexpr, BI: tl.constexpr):
    n = tl.program_id(0)            # b * 2 + channel
    k = tl.program_id(1)            # kept frame 0..NF-1 (= STFT frame k + 2)
    ib = tl.program_id(2)
    i = ib * BI + tl.arange(0, BI)
    q = (k + 2) * HL + i - NFFT // 2  # index into the first-padded signal (never the second pad)
    idx = q - P1                      # index into the signal
    idx = tl.where(idx < 0, -idx, idx)
    idx = tl.where(idx >= S, 2 * (S - 1) - idx, idx)
    b = n // 2
    c = n % 2
    v = tl.load(X + b.to(tl.int64) * sxb + c * sxc + idx.to(tl.int64) * sxt)
    w = tl.load(Win + i)
    tl.store(Fo + ((n * NF + k).to(tl.int64) * NFFT + i), v.to(tl.float32) * w)


@triton.jit
def _norm_in(Zf, Y, Mean, Std, NF, NB, syb, syc, syf, syt, BT: tl.constexpr, BF: tl.constexpr):
    """Zf: float view of the rfft output (B*2, NF, NB, 2), NB = n_fft/2 + 1.
    Y[b, 2*ch + ri, f, t]."""
    b = tl.program_id(0)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    f = tl.program_id(2) * BF + tl.arange(0, BF)
    m = (t < NF)[:, None] & (f < NB - 1)[None, :]
    mean = tl.load(Mean + b)
    inv = 1.0 / (1e-5 + tl.load(Std + b))
    for ch in tl.static_range(2):
        n = b * 2 + ch
        src = Zf + ((n * NF + t[:, None]).to(tl.int64) * NB + f[None, :]) * 2
        dst = Y + b.to(tl.int64) * syb + f[None, :].to(tl.int64) * syf + t[:, None] * syt
        re = tl.load(src, mask=m, other=0.0)
        im = tl.load(src + 1, mask=m, other=0.0)
        tl.store(dst + (2 * ch) * syc, ((re - mean) * inv).to(Y.dtype.element_ty), mask=m)
        tl.store(dst + (2 * ch + 1) * syc, ((im - mean) * inv).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _pack_out(X, Zf, Mean, Std, NF, NFR, NB, NCH, sxb, sxc, sxf, sxt, NO: tl.constexpr,
              CP: tl.constexpr, BT: tl.constexpr, BF: tl.constexpr):
    """X: decoder output (B, NCH = 2 * NO, NB-1, NF) (channel = 2*(source*2 + ch) + re/im), any
    strides. Zf: float view of the complex irfft input (B*NO, NFR = NF + 4, NB, 2); frames 0, 1,
    NF+2, NF+3 and bin NB-1 are zero. All channels of a (frame, bin) tile are loaded as one
    (BT, BF, CP) block (CP = NCH rounded up to a power of two): with a channels-last X (channel
    stride 1) every frame-bin point is one contiguous read. Stores are (re, im) pairs,
    contiguous along bins."""
    b = tl.program_id(0)
    fr = tl.program_id(1) * BT + tl.arange(0, BT)
    f = tl.program_id(2) * BF + tl.arange(0, BF)
    t = fr - 2
    valid = ((t >= 0) & (t < NF))[:, None] & (f < NB - 1)[None, :]
    inb = (fr < NFR)[:, None] & (f < NB)[None, :]
    mean = tl.load(Mean + b)
    std = tl.load(Std + b)
    c = tl.arange(0, CP)
    ptr = (X + b.to(tl.int64) * sxb + f[None, :, None].to(tl.int64) * sxf + t[:, None, None] * sxt
           + c[None, None, :] * sxc)
    x = tl.load(ptr, mask=valid[:, :, None] & (c < NCH)[None, None, :], other=0.0)
    x = x.to(tl.float32)
    xr, xi = tl.split(tl.reshape(x, (BT, BF, CP // 2, 2)))  # (BT, BF, CP/2): source * 2 + ch
    kk = tl.arange(0, CP // 2)
    two = tl.arange(0, 2)
    for o in tl.static_range(NO):
        wsel = (kk == o).to(tl.float32)[None, None, :]
        re = tl.where(valid, tl.sum(xr * wsel, axis=2) * std + mean, 0.0)
        im = tl.where(valid, tl.sum(xi * wsel, axis=2) * std + mean, 0.0)
        n = b * NO + o
        dst = (Zf + ((n * NFR + fr[:, None, None]).to(tl.int64) * NB + f[None, :, None]) * 2
               + two[None, None, :])
        tl.store(dst, tl.join(re, im), mask=inb[:, :, None])


@triton.jit
def _ola_out(Fr, Win, XT, MeanT, StdT, Out, S, NFR, sxtb, sxtc, sxtt, OFF, NO,
             NFFT: tl.constexpr, HL: tl.constexpr, BT: tl.constexpr):
    """Fr: irfft frames (B*NO, NFR, NFFT). Out[n, t] = OLA(window * frames)[OFF + t] /
    envelope[OFF + t] + XT[b, o, t] * stdt[b] + meant[b], with n = b * NO + o."""
    n = tl.program_id(0)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    tm = t < S
    jj = t + OFF
    acc = tl.zeros((BT,), tl.float32)
    env = tl.zeros((BT,), tl.float32)
    for mm in tl.static_range(NFFT // HL):
        k = jj // HL - mm
        off = jj - k * HL
        ok = tm & (k >= 0) & (k < NFR)
        w = tl.load(Win + off, mask=ok, other=0.0)
        v = tl.load(Fr + (n * NFR + k).to(tl.int64) * NFFT + off, mask=ok, other=0.0)
        acc += v * w
        env += w * w
    b = n // NO
    o = n % NO
    xp = XT + b.to(tl.int64) * sxtb + t.to(tl.int64) * sxtt
    xt = tl.load(xp + o * sxtc, mask=tm, other=0.0).to(tl.float32)
    y = acc / env + (xt * tl.load(StdT + b) + tl.load(MeanT + b))
    tl.store(Out + n.to(tl.int64) * S + t, y, mask=tm)


_WIN: dict = {}


def _win(n, dev):
    k = (n, dev)
    if k not in _WIN:
        _WIN[k] = torch.hann_window(n, device=dev)
    return _WIN[k]


def spec_in(mix, nfft=4096, hl=1024, out_dtype=torch.float32, channels_last=False):
    """mix (B, 2, S) -> (x (B, 4, nfft/2, le) normalised encoder input, mean (B,), std (B,))."""
    B, C, S = mix.shape
    assert C == 2
    le = int(math.ceil(S / hl))
    win = _win(nfft, mix.device)
    fo = torch.empty(B * 2, le, nfft, device=mix.device, dtype=torch.float32)
    BI = 1024
    grid = (B * 2, le, nfft // BI)
    _frames[grid](mix, fo, win, S, *mix.stride(), le, NFFT=nfft, HL=hl, P1=hl // 2 * 3, BI=BI,
                  num_warps=4)
    z = torch.fft.rfft(fo, dim=-1, norm='ortho')                  # (B*2, le, nfft/2 + 1)
    zf = torch.view_as_real(z)
    nb = nfft // 2 + 1
    # unbiased, as x.std() in HTDemucs.forward
    std, mean = torch.std_mean(zf[:, :, :nb - 1].view(B, 2, le, nb - 1, 2), dim=(1, 2, 3, 4))
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    y = torch.empty(B, 4, nb - 1, le, device=mix.device, dtype=out_dtype, memory_format=fmt)
    BT, BF = 32, 64
    grid = (B, triton.cdiv(le, BT), triton.cdiv(nb - 1, BF))
    _norm_in[grid](zf, y, mean, std, le, nb, *y.stride(), BT=BT, BF=BF, num_warps=4)
    return y, mean, std


def spec_out(x, mean, std, xt, meant, stdt, S, nfft=4096, hl=1024):
    """x: freq-branch decoder output (B, 4 * nsrc, nfft/2, le); xt: time-branch output
    (B, 2 * nsrc, S). mean/std/meant/stdt: (B,) FP32. Returns time + freq branch in FP32,
    (B, nsrc, 2, S), as HTDemucs.forward."""
    B, NCH, F, le = x.shape
    assert NCH % 4 == 0 and F == nfft // 2 and xt.shape[1] * 2 == NCH
    NO = NCH // 2
    CP = triton.next_power_of_2(NCH)
    nb = F + 1
    nfr = le + 4
    zc = torch.empty(B * NO, nfr, nb, device=x.device, dtype=torch.complex64)
    zf = torch.view_as_real(zc)
    BT, BF = 8, 64 * 16 // CP
    grid = (B, triton.cdiv(nfr, BT), triton.cdiv(nb, BF))
    _pack_out[grid](x, zf, mean, std, le, nfr, nb, NCH, *x.stride(), NO=NO, CP=CP, BT=BT, BF=BF,
                    num_warps=4)
    fr = torch.fft.irfft(zc, n=nfft, dim=-1, norm='ortho')        # (B*NO, nfr, nfft)
    out = torch.empty(B, NO // 2, 2, S, device=x.device, dtype=torch.float32)
    pad = hl // 2 * 3
    BT2 = 1024
    _ola_out[(B * NO, triton.cdiv(S, BT2))](fr, _win(nfft, x.device), xt, meant, stdt, out, S, nfr,
                                            *xt.stride(), nfft // 2 + pad, NO, NFFT=nfft, HL=hl,
                                            BT=BT2, num_warps=4)
    return out
