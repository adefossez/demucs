# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""Triton kernels for the DConv residual branch of HTDemucs.

One DConv layer is
    h = conv1d(y, W1, k=3, dilation d) + b1          (C -> H = C/8 channels)
    h = gelu(GroupNorm(1, H)(h))                     (statistics over all of (H, T) of each row)
    z = W2 h + b2                                    (H -> 2C, 1x1)
    z = GroupNorm(1, 2C)(z)
    y = y + scale * (z[:C] * sigmoid(z[C:]))
applied to rows n of a (N, C, T) view. In the frequency branch the rows are (batch, frequency)
pairs of a (B, C, Fr, T) tensor; the kernels address that layout directly through strides, so the
permute + copy before and after the branch disappear.

Five launches per layer instead of ~10 plus copies:
    k1:  conv3 + bias -> h (stored, H = C/8 so it is small), per-tile (count, mean, M2) of h
    fin: combine the tiles of each row (Chan's parallel formula) -> mean, rstd
    k2:  GN1 + gelu + 1x1 -> per-tile statistics of z (z is not stored)
    fin
    k3:  recompute GN1 + gelu + 1x1, GN2, GLU, scale, residual add, store y
The 2C-channel tensor z, the largest in the branch, never touches memory. Statistics are FP32.

With `gram=True` (used by the FP16 path), the statistics of z come from the H x H Gram matrix of
the GN1 + gelu output instead of a second pass over the 1x1 conv (k2g + fin2):
mean(z) and var(z) follow from W2, b2, the mean and the covariance of h, so that pass costs H^2
instead of H * 2C multiply-adds per time step.
"""
import json
import os

import torch
import triton
import triton.language as tl

from .utils import triton_cache_dir


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def _k1(y_ptr, w1_ptr, b1_ptr, h_ptr, part_ptr, C, H, T, Fr, sB, sF, sC, sT, dil, nT,
        HP: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr, IEEE: tl.constexpr):
    n = tl.program_id(0)
    tile = tl.program_id(1)
    base = (n // Fr).to(tl.int64) * sB + (n % Fr) * sF
    t = tile * BT + tl.arange(0, BT)
    hrow = tl.arange(0, HP)
    hm = hrow < H
    acc = tl.zeros((HP, BT), tl.float32)
    for j in tl.static_range(3):
        ts = t + (j - 1) * dil
        tmask = (ts >= 0) & (ts < T)
        for c0 in range(0, C, BK):
            c = c0 + tl.arange(0, BK)
            cm = c < C
            x = tl.load(y_ptr + base + c[:, None] * sC + ts[None, :] * sT,
                        mask=cm[:, None] & tmask[None, :], other=0.0)
            w = tl.load(w1_ptr + hrow[:, None] * (C * 3) + c[None, :] * 3 + j,
                        mask=hm[:, None] & cm[None, :], other=0.0)
            if IEEE:
                acc += tl.dot(w, x, input_precision="ieee")
            else:
                acc += tl.dot(w, x)
    b = tl.load(b1_ptr + hrow, mask=hm, other=0.0).to(tl.float32)
    h = acc + b[:, None]
    valid = hm[:, None] & (t < T)[None, :]
    tl.store(h_ptr + n.to(tl.int64) * H * T + hrow[:, None] * T + t[None, :],
             h.to(h_ptr.dtype.element_ty), mask=valid)
    cnt = tl.sum(tl.sum(valid.to(tl.float32), 1), 0)
    mean = tl.sum(tl.sum(tl.where(valid, h, 0.0), 1), 0) / cnt
    d = tl.where(valid, h - mean, 0.0)
    m2 = tl.sum(tl.sum(d * d, 1), 0)
    p = part_ptr + (n * nT + tile) * 3
    tl.store(p, cnt)
    tl.store(p + 1, mean)
    tl.store(p + 2, m2)


@triton.jit
def _fin(part_ptr, st_ptr, nT, eps, BLK: tl.constexpr):
    n = tl.program_id(0)
    tot = 0.0
    s = 0.0
    for i in range(0, nT, BLK):
        idx = i + tl.arange(0, BLK)
        m = idx < nT
        cnt = tl.load(part_ptr + (n * nT + idx) * 3, mask=m, other=0.0)
        mu = tl.load(part_ptr + (n * nT + idx) * 3 + 1, mask=m, other=0.0)
        tot += tl.sum(cnt, 0)
        s += tl.sum(cnt * mu, 0)
    M = s / tot
    m2 = 0.0
    for i in range(0, nT, BLK):
        idx = i + tl.arange(0, BLK)
        m = idx < nT
        cnt = tl.load(part_ptr + (n * nT + idx) * 3, mask=m, other=0.0)
        mu = tl.load(part_ptr + (n * nT + idx) * 3 + 1, mask=m, other=0.0)
        q = tl.load(part_ptr + (n * nT + idx) * 3 + 2, mask=m, other=0.0)
        m2 += tl.sum(q + cnt * (mu - M) * (mu - M), 0)
    var = m2 / tot
    tl.store(st_ptr + n * 2, M)
    tl.store(st_ptr + n * 2 + 1, 1.0 / tl.sqrt(var + eps))


@triton.jit
def _hg(h_ptr, st1_ptr, g1_ptr, be1_ptr, n, t, H, T, HP: tl.constexpr):
    hrow = tl.arange(0, HP)
    hm = hrow < H
    tm = t < T
    hv = tl.load(h_ptr + n.to(tl.int64) * H * T + hrow[:, None] * T + t[None, :],
                 mask=hm[:, None] & tm[None, :], other=0.0).to(tl.float32)
    mean = tl.load(st1_ptr + n * 2)
    rstd = tl.load(st1_ptr + n * 2 + 1)
    g = tl.load(g1_ptr + hrow, mask=hm, other=0.0).to(tl.float32)
    be = tl.load(be1_ptr + hrow, mask=hm, other=0.0).to(tl.float32)
    hn = (hv - mean) * rstd * g[:, None] + be[:, None]
    hg = _gelu(hn)
    return tl.where(hm[:, None] & tm[None, :], hg, 0.0)


@triton.jit
def _k2(h_ptr, st1_ptr, g1_ptr, be1_ptr, w2_ptr, b2_ptr, part_ptr, C, H, T, nT,
        HP: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, IEEE: tl.constexpr):
    n = tl.program_id(0)
    tile = tl.program_id(1)
    t = tile * BT + tl.arange(0, BT)
    tm = t < T
    hrow = tl.arange(0, HP)
    hm = hrow < H
    hg = _hg(h_ptr, st1_ptr, g1_ptr, be1_ptr, n, t, H, T, HP).to(w2_ptr.dtype.element_ty)
    tot = 0.0
    rmean = 0.0
    rm2 = 0.0
    for m0 in range(0, 2 * C, BM):
        r = m0 + tl.arange(0, BM)
        rmk = r < 2 * C
        w = tl.load(w2_ptr + r[:, None] * H + hrow[None, :], mask=rmk[:, None] & hm[None, :],
                    other=0.0)
        if IEEE:
            z = tl.dot(w, hg, input_precision="ieee")
        else:
            z = tl.dot(w, hg)
        z += tl.load(b2_ptr + r, mask=rmk, other=0.0).to(tl.float32)[:, None]
        valid = rmk[:, None] & tm[None, :]
        cnt = tl.sum(tl.sum(valid.to(tl.float32), 1), 0)
        zm = tl.sum(tl.sum(tl.where(valid, z, 0.0), 1), 0) / cnt
        d = tl.where(valid, z - zm, 0.0)
        q = tl.sum(tl.sum(d * d, 1), 0)
        new = tot + cnt
        delta = zm - rmean
        rmean = rmean + delta * cnt / new
        rm2 = rm2 + q + delta * delta * tot * cnt / new
        tot = new
    p = part_ptr + (n * nT + tile) * 3
    tl.store(p, tot)
    tl.store(p + 1, rmean)
    tl.store(p + 2, rm2)


@triton.jit
def _k2g(h_ptr, st1_ptr, g1_ptr, be1_ptr, part_ptr, H, T, nT, HP: tl.constexpr, BT: tl.constexpr,
         CAST: tl.constexpr):
    """Per tile: Gram matrix G = hg hg^T (HP x HP) and column sum s = sum_t hg (HP) of the
    GN1 + gelu output, in FP32 (IEEE). hg is first rounded to the weight dtype exactly as k3
    sees it. From these and W2/b2 the mean and variance of z = W2 hg + b2 over (2C, T) follow
    without forming z (see _fin2)."""
    n = tl.program_id(0)
    tile = tl.program_id(1)
    t = tile * BT + tl.arange(0, BT)
    hg = _hg(h_ptr, st1_ptr, g1_ptr, be1_ptr, n, t, H, T, HP)
    if CAST:
        hg = hg.to(tl.float16).to(tl.float32)
    G = tl.dot(hg, tl.trans(hg), input_precision="ieee")
    sv = tl.sum(hg, 1)
    base = part_ptr + (n * nT + tile).to(tl.int64) * (HP * HP + HP)
    i = tl.arange(0, HP)
    tl.store(base + i[:, None] * HP + i[None, :], G)
    tl.store(base + HP * HP + i, sv)


@triton.jit
def _fin2(part_ptr, st_ptr, M_ptr, W2_ptr, b2_ptr, nT, T, C2, H, eps,
          HP: tl.constexpr, RB: tl.constexpr):
    """Per row: mu = mean_t hg, Sig = cov_t(hg); a_r = w_r.mu + b_r;
    mean_z = mean_r a_r;  var_z = sum_ij M_ij Sig_ij + var_r(a_r)  with M = W2^T W2 / 2C."""
    n = tl.program_id(0)
    i = tl.arange(0, HP)
    G = tl.zeros((HP, HP), tl.float32)
    sv = tl.zeros((HP,), tl.float32)
    for k in range(0, nT):
        base = part_ptr + (n * nT + k).to(tl.int64) * (HP * HP + HP)
        G += tl.load(base + i[:, None] * HP + i[None, :])
        sv += tl.load(base + HP * HP + i)
    mu = sv / T
    Sig = G / T - mu[:, None] * mu[None, :]
    hm = i < H
    M = tl.load(M_ptr + i[:, None] * H + i[None, :], mask=hm[:, None] & hm[None, :], other=0.0)
    vin = tl.sum(tl.sum(M * Sig, 1), 0)
    # a_r over the 2C output channels, two passes (mean, then centred sum of squares)
    sa = 0.0
    for r0 in range(0, C2, RB):
        r = r0 + tl.arange(0, RB)
        rm = r < C2
        w = tl.load(W2_ptr + r[:, None] * H + i[None, :], mask=rm[:, None] & hm[None, :],
                    other=0.0).to(tl.float32)
        a = tl.sum(w * mu[None, :], 1) + tl.load(b2_ptr + r, mask=rm, other=0.0).to(tl.float32)
        sa += tl.sum(tl.where(rm, a, 0.0), 0)
    ma = sa / C2
    qa = 0.0
    for r0 in range(0, C2, RB):
        r = r0 + tl.arange(0, RB)
        rm = r < C2
        w = tl.load(W2_ptr + r[:, None] * H + i[None, :], mask=rm[:, None] & hm[None, :],
                    other=0.0).to(tl.float32)
        a = tl.sum(w * mu[None, :], 1) + tl.load(b2_ptr + r, mask=rm, other=0.0).to(tl.float32)
        d = tl.where(rm, a - ma, 0.0)
        qa += tl.sum(d * d, 0)
    var = vin + qa / C2
    tl.store(st_ptr + n * 2, ma)
    tl.store(st_ptr + n * 2 + 1, 1.0 / tl.sqrt(var + eps))


@triton.jit
def _k3(y_ptr, out_ptr, h_ptr, st1_ptr, g1_ptr, be1_ptr, w2_ptr, b2_ptr, st2_ptr, g2_ptr, be2_ptr,
        ls_ptr, C, H, T, Fr, sB, sF, sC, sT,
        HP: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, IEEE: tl.constexpr):
    n = tl.program_id(0)
    tile = tl.program_id(1)
    base = (n // Fr).to(tl.int64) * sB + (n % Fr) * sF
    t = tile * BT + tl.arange(0, BT)
    tm = t < T
    hrow = tl.arange(0, HP)
    hm = hrow < H
    hg = _hg(h_ptr, st1_ptr, g1_ptr, be1_ptr, n, t, H, T, HP).to(w2_ptr.dtype.element_ty)
    mean2 = tl.load(st2_ptr + n * 2)
    rstd2 = tl.load(st2_ptr + n * 2 + 1)
    for c0 in range(0, C, BM):
        r = c0 + tl.arange(0, BM)
        rmk = r < C
        wa = tl.load(w2_ptr + r[:, None] * H + hrow[None, :], mask=rmk[:, None] & hm[None, :],
                     other=0.0)
        wg = tl.load(w2_ptr + (r + C)[:, None] * H + hrow[None, :],
                     mask=rmk[:, None] & hm[None, :], other=0.0)
        if IEEE:
            za = tl.dot(wa, hg, input_precision="ieee")
            zg = tl.dot(wg, hg, input_precision="ieee")
        else:
            za = tl.dot(wa, hg)
            zg = tl.dot(wg, hg)
        za += tl.load(b2_ptr + r, mask=rmk, other=0.0).to(tl.float32)[:, None]
        zg += tl.load(b2_ptr + r + C, mask=rmk, other=0.0).to(tl.float32)[:, None]
        ga = tl.load(g2_ptr + r, mask=rmk, other=0.0).to(tl.float32)
        bea = tl.load(be2_ptr + r, mask=rmk, other=0.0).to(tl.float32)
        gg = tl.load(g2_ptr + r + C, mask=rmk, other=0.0).to(tl.float32)
        beg = tl.load(be2_ptr + r + C, mask=rmk, other=0.0).to(tl.float32)
        za = (za - mean2) * rstd2 * ga[:, None] + bea[:, None]
        zg = (zg - mean2) * rstd2 * gg[:, None] + beg[:, None]
        ls = tl.load(ls_ptr + r, mask=rmk, other=0.0).to(tl.float32)
        o = za * tl.sigmoid(zg) * ls[:, None]
        msk = rmk[:, None] & tm[None, :]
        off = base + r[:, None] * sC + t[None, :] * sT
        yv = tl.load(y_ptr + off, mask=msk, other=0.0).to(tl.float32)
        tl.store(out_ptr + off, (yv + o).to(out_ptr.dtype.element_ty), mask=msk)


def _pow2(x):
    p = 16
    while p < x:
        p *= 2
    return p


class DConvParams:
    """Weights of one DConv layer in the kernel layouts and dtype, on `device`."""

    def __init__(self, layer, dtype, device):
        c1, n1, _, c2, n2, _, ls = layer
        self.C = c1.in_channels
        self.H = c1.out_channels
        self.dil = c1.dilation[0]

        def cv(t):
            return t.detach().to(device=device, dtype=dtype).contiguous()

        def f32(t):
            return t.detach().to(device=device, dtype=torch.float32).contiguous()

        self.w1, self.b1 = cv(c1.weight), cv(c1.bias)
        self.w2, self.b2 = cv(c2.weight.reshape(c2.weight.shape[0], -1)), cv(c2.bias)
        self.g1, self.be1, self.eps1 = f32(n1.weight), f32(n1.bias), n1.eps
        self.g2, self.be2, self.eps2 = f32(n2.weight), f32(n2.bias), n2.eps
        self.ls = f32(ls.scale)
        w2f = self.w2.float()  # the weights k3 actually uses (already rounded to dtype)
        self.M = (w2f.t() @ w2f / w2f.shape[0]).contiguous()  # (H, H) = W2^T W2 / 2C


# Tile size and warps per layer shape, tuned once per GPU model and stored next to Triton's own
# kernel cache (TRITON_CACHE_DIR, by default ~/.triton/cache).
_TUNE: dict = {}
_TUNE_FILE = os.path.join(triton_cache_dir(), 'demucs_fast_dconv_tune.json')


def _tune_load():
    try:
        with open(_TUNE_FILE) as fh:
            return {k: tuple(v) for k, v in json.load(fh).items()}
    except (OSError, ValueError):
        return {}


def _tune_save():
    try:
        os.makedirs(os.path.dirname(_TUNE_FILE), exist_ok=True)
        tmp = f'{_TUNE_FILE}.{os.getpid()}'
        with open(tmp, 'w') as fh:
            json.dump(_TUNE, fh)
        os.replace(tmp, _TUNE_FILE)
    except OSError:
        pass


_TUNE.update(_tune_load())


def dconv_layer(y, P: DConvParams, out=None, ieee=True, gram=False):
    """One DConv layer on y. y: (N, C, T) or (B, C, Fr, T) (frequency branch, rows = (b, f)).
    Returns y + branch (written to `out`, which may be y itself). Tile size and warps are tuned
    once per shape/layout/dtype (timed on a scratch copy, never while a CUDA graph is being
    captured)."""
    T = y.shape[-1]
    key = (f'{torch.cuda.get_device_name(y.device)}|{tuple(y.shape)}|{tuple(y.stride())}|'
           f'{y.dtype}|{ieee}|{gram}|{P.C}|{P.dil}')
    cfg = _TUNE.get(key)
    if cfg is None:
        default = (64 if (T <= 512 or y.dtype == torch.float32) else 128, 4)
        if torch.cuda.is_current_stream_capturing():
            cfg = default
        else:
            cfg = _TUNE[key] = _tune(y, P, ieee, gram, default)
            _tune_save()
    BT, nw = cfg
    return _dconv_run(y, P, out, ieee, BT, gram, nw)


def _tune(y, P, ieee, gram, default):
    T = y.shape[-1]
    if y.dtype == torch.float32:
        cands = [(32, 4), (64, 4)] if T <= 512 else [(64, 4), (64, 8), (128, 8)]
    else:
        cands = [(32, 4), (64, 4), (64, 8)] if T <= 512 else [(128, 4), (128, 8), (256, 8)]
    if default not in cands:
        cands.append(default)
    src = y.clone()
    dst = torch.empty_like(y)
    best, cfg = None, default
    for bt, nw in cands:
        try:
            _dconv_run(src, P, dst, ieee, bt, gram, nw)
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(3):
                _dconv_run(src, P, dst, ieee, bt, gram, nw)
            e1.record()
            torch.cuda.synchronize()
            t = e0.elapsed_time(e1)
        except Exception:  # e.g. out of shared memory for large FP32 tiles
            continue
        if best is None or t < best:
            best, cfg = t, (bt, nw)
    del src, dst
    return cfg


def _dconv_run(y, P, out, ieee, BT, gram, nw):
    if y.dim() == 4:
        B, C, Fr, T = y.shape
        sB, sC, sF, sT = y.stride()
        N = B * Fr
    else:
        B, C, T = y.shape
        sB, sC, sT = y.stride()
        sF, Fr, N = 0, 1, B
    assert C == P.C
    H = P.H
    HP = _pow2(H)
    f32 = y.dtype == torch.float32
    nT = triton.cdiv(T, BT)
    dev = y.device
    h = torch.empty(N, H, T, device=dev, dtype=y.dtype)
    part = torch.empty(N, nT, 3, device=dev, dtype=torch.float32)
    st1 = torch.empty(N, 2, device=dev, dtype=torch.float32)
    st2 = torch.empty(N, 2, device=dev, dtype=torch.float32)
    if out is None:
        out = torch.empty_like(y)
    BK = 16 if C <= 48 else 32
    BM = 64 if (C >= 96 and not f32) else 32
    grid = (N, nT)
    ieee = ieee and f32
    _k1[grid](y, P.w1, P.b1, h, part, C, H, T, Fr, sB, sF, sC, sT, P.dil, nT, HP=HP, BK=BK, BT=BT,
              IEEE=ieee, num_warps=nw)
    _fin[(N,)](part, st1, nT, P.eps1, BLK=128)
    if gram:
        part2 = torch.empty(N, nT, HP * HP + HP, device=dev, dtype=torch.float32)
        _k2g[grid](h, st1, P.g1, P.be1, part2, H, T, nT, HP=HP, BT=BT,
                   CAST=y.dtype == torch.float16, num_warps=nw)
        _fin2[(N,)](part2, st2, P.M, P.w2, P.b2, nT, T, 2 * C, H, P.eps2, HP=HP, RB=64,
                    num_warps=4)
    else:
        _k2[grid](h, st1, P.g1, P.be1, P.w2, P.b2, part, C, H, T, nT, HP=HP, BM=BM, BT=BT,
                  IEEE=ieee, num_warps=nw)
        _fin[(N,)](part, st2, nT, P.eps2, BLK=128)
    _k3[grid](y, out, h, st1, P.g1, P.be1, P.w2, P.b2, st2, P.g2, P.be2, P.ls, C, H, T, Fr,
              sB, sF, sC, sT, HP=HP, BM=BM, BT=BT, IEEE=ieee, num_warps=nw)
    return out
