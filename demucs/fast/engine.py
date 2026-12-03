# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# mypy: ignore-errors
"""A functional re-implementation of the HTDemucs forward pass (eval mode) for batches of
segments, plus CUDA-graph replay.

Same operations, same order, same weights as `demucs.htdemucs.HTDemucs.forward`, but
    * no host synchronisation inside the forward, so it can be captured in a CUDA graph,
    * any batch of segments at once,
    * GroupNorm/LayerNorm statistics always accumulated in FP32,
    * two arithmetic modes:
        fp16: FP16 storage, FP32 statistics, Triton kernels for every heavy operation
              (implicit-GEMM convs with fused bias/GELU/GLU/skip/crop, DConv branch, flash
              attention, linears with fused bias/GELU/LayerScale residual, GroupNorm(1),
              STFT/iSTFT glue), FP16 accumulation in the tensor-core products.
        fp32: the model's own FP32 arithmetic (cuDNN convs, PyTorch attention and linears,
              torch.stft) with two FP32 Triton kernels (DConv branch, GroupNorm(1)) that
              compute the same thing with fewer launches; the result agrees with the
              PyTorch forward to FP32 rounding.
`demucs.fast.support.check_model` lists the model configurations this supports.
"""
import math
import weakref

import torch
import torch.nn.functional as F

from ..transformer import create_2d_sin_embedding, create_sin_embedding

F32, F16 = torch.float32, torch.float16


class Engine:
    """Forward of one HTDemucs sub-model on a batch of segments (B, 2, S) -> (B, nsrc, 2, S),
    with S = int(model.segment * model.samplerate)."""

    def __init__(self, model, fp16: bool, device):
        # weak reference: the engine is cached per model and must not keep the model alive
        self._mref = weakref.ref(model)
        self.fp16 = fp16
        self.device = torch.device(device)
        self.S = int(model.segment * model.samplerate)
        self.nfft = model.nfft
        self.hl = model.hop_length
        self.nsrc = len(model.sources)
        dt = F16 if fp16 else F32
        self.dt = dt                       # convs, DConv, transformer, attention
        self.channels_last = fp16
        # FP16 accumulation in the tensor-core products of the FP16 convolutions, linears and
        # attention (twice the FP32-accumulation rate on consumer GPUs)
        self.acc16 = fp16
        self._consts: dict = {}

    # ------------------------------------------------------------------ helpers
    @property
    def m(self):
        return self._mref()

    def const(self, key, fn):
        v = self._consts.get(key)
        if v is None:
            v = fn()
            self._consts[key] = v
        return v

    def W(self, t, dtype):
        """Parameter t on the engine device in dtype (cached)."""
        if t is None:
            return None
        return self.const(('w', id(t), dtype), lambda: t.detach().to(
            device=self.device, dtype=dtype).contiguous())

    # ------------------------------------------------------------------ STFT (fp32 mode)
    def spec(self, mix):
        hl, nfft = self.hl, self.nfft
        le = int(math.ceil(mix.shape[-1] / hl))
        pad = hl // 2 * 3
        x = F.pad(mix, (pad, pad + le * hl - mix.shape[-1]), mode='reflect')
        B, C, N = x.shape
        win = self.const('win', lambda: torch.hann_window(nfft, device=self.device))
        z = torch.stft(x.reshape(-1, N), nfft, hl, window=win, win_length=nfft, normalized=True,
                       center=True, return_complex=True, pad_mode='reflect')
        z = z.view(B, C, z.shape[-2], z.shape[-1])[..., :-1, :]
        return z[..., 2:2 + le]

    def ispec(self, z, length):
        hl = self.hl
        z = F.pad(z, (0, 0, 0, 1))
        z = F.pad(z, (2, 2))
        pad = hl // 2 * 3
        le = hl * int(math.ceil(length / hl)) + 2 * pad
        *other, freqs, frames = z.shape
        n_fft = 2 * freqs - 2
        win = self.const('win', lambda: torch.hann_window(n_fft, device=self.device))
        # torch.istft(normalized=True, center=True, length=le) without its host-synchronising
        # envelope check (which cannot run inside a CUDA graph):
        # irfft (ortho) -> window -> overlap-add -> / window envelope.
        fr = torch.fft.irfft(z.reshape(-1, freqs, frames), n=n_fft, dim=1, norm='ortho')
        fr = fr * win[None, :, None]
        lout = n_fft + hl * (frames - 1)
        y = F.fold(fr, (1, lout), (1, n_fft), stride=(1, hl)).view(fr.shape[0], lout)
        env = self.const(('env', frames), lambda: F.fold(
            (win ** 2)[None, :, None].expand(1, n_fft, frames).contiguous(), (1, lout),
            (1, n_fft), stride=(1, hl)).view(lout))
        st = n_fft // 2
        y = y[:, st:st + le] / env[st:st + le]
        x = y.view(*other, le)
        return x[..., pad:pad + length]

    # ------------------------------------------------------------------ conv blocks
    def dconv(self, y, D):
        from .dconv import DConvParams, dconv_layer
        dt = self.dt
        y = y.to(dt)
        if not y.is_contiguous() and not y.is_contiguous(memory_format=torch.channels_last):
            y = y.contiguous()
        for layer in D.layers:
            P = self.const(('dcp', id(layer)), lambda: DConvParams(layer, dt, self.device))
            y = dconv_layer(y, P, out=y, ieee=not self.fp16, gram=self.fp16)
        return y

    def conv(self, x, c, transposed=False):
        """fp32 mode: the PyTorch convolution of module c."""
        w, b = self.W(c.weight, F32), self.W(c.bias, F32)
        if x.dim() == 4:
            if transposed:
                return F.conv_transpose2d(x, w, b, c.stride)
            return F.conv2d(x, w, b, c.stride, c.padding, c.dilation)
        if transposed:
            return F.conv_transpose1d(x, w, b, c.stride)
        return F.conv1d(x, w, b, c.stride, c.padding, c.dilation)

    def cw(self, c, transposed=False):
        from .conv import ConvW
        return self.const(('cw', id(c)), lambda: ConvW(c, F16, self.device, transposed))

    def enc(self, L, x, freq):
        if not freq:
            le = x.shape[-1]
            if le % L.stride:
                x = F.pad(x, (0, L.stride - le % L.stride))
        if self.fp16:
            from .conv import conv_fwd
            y = conv_fwd(x.to(F16), self.cw(L.conv), act=1, acc16=self.acc16, channels_last=True)
            y = self.dconv(y, L.dconv)
            return conv_fwd(y, self.cw(L.rewrite), act=2, acc16=self.acc16, channels_last=True)
        y = F.gelu(self.conv(x, L.conv))
        y = self.dconv(y, L.dconv)
        return F.glu(self.conv(y, L.rewrite), 1)

    def dec(self, L, x, skip, length, freq):
        if freq and x.dim() == 3:
            B, C, T = x.shape
            x = x.view(B, L.chin, -1, T)
        if self.fp16:
            from .conv import conv_fwd, conv_tr
            y = conv_fwd(x.to(F16), self.cw(L.rewrite), act=2, skip=skip.to(F16), acc16=self.acc16,
                         channels_last=True)
            y = self.dconv(y, L.dconv)
            return conv_tr(y, self.cw(L.conv_tr, True), act=0 if L.last else 1, crop=L.pad,
                           length=None if freq else length, acc16=self.acc16, channels_last=True)
        y = F.glu(self.conv(x + skip, L.rewrite), 1)
        y = self.dconv(y, L.dconv)
        z = self.conv(y, L.conv_tr, transposed=True)
        if freq:
            if L.pad:
                z = z[..., L.pad:-L.pad, :]
        else:
            z = z[..., L.pad:L.pad + length]
        if not L.last:
            z = F.gelu(z)
        return z

    # ------------------------------------------------------------------ transformer
    def ln(self, x, n):
        return F.layer_norm(x, n.normalized_shape, self.W(n.weight, x.dtype),
                            self.W(n.bias, x.dtype), n.eps)

    def norm_out(self, x, n):
        # MyGroupNorm(1, C) on (B, T, C): statistics over all tokens and channels of each item.
        from .norm import group_norm1_tokens
        return group_norm1_tokens(x.contiguous(), self.W(n.weight, F32), self.W(n.bias, F32),
                                  n.eps)

    def attention(self, q, k, v):
        if self.fp16:
            from .attention import attention
            B, H, Nq, D = q.shape
            obuf = torch.empty(B, Nq, H, D, device=q.device, dtype=F16)
            attention(q, k, v, acc16=self.acc16, out=obuf.permute(0, 2, 1, 3))
            return obuf.permute(0, 2, 1, 3)
        return F.scaled_dot_product_attention(q, k, v)

    def lin(self, x, w, b, gelu=False, res=None, scale=None):
        """x @ w.T + b, optional GELU; with res/scale: res + scale * (...) (residual +
        LayerScale)."""
        if self.fp16:
            from .gemm import linear
            return linear(x, w, b, acc16=self.acc16, gelu=gelu, res=res, scale=scale)
        y = F.linear(x, w, b)
        if gelu:
            y = F.gelu(y)
        if res is not None:
            return res + scale * y
        return y

    def mha(self, A, xq, xkv, self_attn, res=None, scale=None):
        dt = self.dt
        B, Nq, C = xq.shape
        H = A.num_heads
        D = C // H
        Wi, bi = self.W(A.in_proj_weight, dt), self.W(A.in_proj_bias, dt)
        if self_attn:
            qkv = self.lin(xq, Wi, bi).view(B, Nq, 3, H, D).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            Nk = xkv.shape[1]
            Wq = self.const(('wq', id(A)), lambda: Wi[:C].contiguous())
            Wkv = self.const(('wkv', id(A)), lambda: Wi[C:].contiguous())
            bq = self.const(('bq', id(A)), lambda: bi[:C].contiguous())
            bkv = self.const(('bkv', id(A)), lambda: bi[C:].contiguous())
            q = self.lin(xq, Wq, bq).view(B, Nq, H, D).transpose(1, 2)
            kv = self.lin(xkv, Wkv, bkv).view(B, Nk, 2, H, D).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]
        o = self.attention(q, k, v)
        o = o.transpose(1, 2).reshape(B, Nq, C)
        return self.lin(o, self.W(A.out_proj.weight, dt), self.W(A.out_proj.bias, dt), res=res,
                        scale=scale)

    def ffn(self, L, x, res=None, scale=None):
        dt = self.dt
        h = self.lin(x, self.W(L.linear1.weight, dt), self.W(L.linear1.bias, dt), gelu=True)
        return self.lin(h, self.W(L.linear2.weight, dt), self.W(L.linear2.bias, dt), res=res,
                        scale=scale)

    def tlayer(self, L, x, kv=None):
        dt = self.dt
        g1, g2 = self.W(L.gamma_1.scale, dt), self.W(L.gamma_2.scale, dt)
        if kv is None:
            h = self.ln(x, L.norm1)
            x = self.mha(L.self_attn, h, h, True, res=x, scale=g1)
            x = self.ffn(L, self.ln(x, L.norm2), res=x, scale=g2)
        else:
            x = self.mha(L.cross_attn, self.ln(x, L.norm1), self.ln(kv, L.norm2), False, res=x,
                         scale=g1)
            x = self.ffn(L, self.ln(x, L.norm3), res=x, scale=g2)
        return self.norm_out(x, L.norm_out)

    def transformer(self, x, xt):
        T = self.m.crosstransformer
        dt = self.dt
        B, C, Fr, T1 = x.shape
        pos2d = self.const(('pos2d', C, Fr, T1), lambda: create_2d_sin_embedding(
            C, Fr, T1, self.device, T.max_period).permute(0, 3, 2, 1).reshape(
                1, T1 * Fr, C).contiguous().to(dt))
        x = x.permute(0, 3, 2, 1).reshape(B, T1 * Fr, C)       # b c fr t1 -> b (t1 fr) c
        x = self.ln(x.to(dt), T.norm_in) + T.weight_pos_embed * pos2d
        B, C, T2 = xt.shape
        pos1d = self.const(('pos1d', T2, C), lambda: create_sin_embedding(
            T2, C, shift=0, device=self.device, max_period=T.max_period).permute(
                1, 0, 2).contiguous().to(dt))
        xt = xt.transpose(1, 2)
        xt = self.ln(xt.to(dt), T.norm_in_t) + T.weight_pos_embed * pos1d
        for i in range(T.num_layers):
            if i % 2 == T.classic_parity:
                x = self.tlayer(T.layers[i], x)
                xt = self.tlayer(T.layers_t[i], xt)
            else:
                old_x = x
                x = self.tlayer(T.layers[i], x, xt)
                xt = self.tlayer(T.layers_t[i], xt, old_x)
        x = x.reshape(B, T1, Fr, C).permute(0, 3, 2, 1)       # b (t1 fr) c -> b c fr t1
        xt = xt.transpose(1, 2)
        return x, xt

    def updown(self, c, x):
        dt = self.dt
        return F.conv1d(x.to(dt), self.W(c.weight, dt), self.W(c.bias, dt))

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def __call__(self, mix):
        m = self.m
        S = self.S
        assert mix.shape[-1] == S
        if self.fp16:
            from .stft import spec_in, spec_out
            x, mean, std = spec_in(mix, self.nfft, self.hl, out_dtype=F16, channels_last=True)
            B, _, Fq, T = x.shape
        else:
            z = self.spec(mix)
            B, C, Fq, T = z.shape
            x = torch.view_as_real(z).permute(0, 1, 4, 2, 3).reshape(B, C * 2, Fq, T)
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved, saved_t, lengths_t = [], [], []
        for idx in range(len(m.encoder)):
            lengths_t.append(xt.shape[-1])
            xt = self.enc(m.tencoder[idx], xt, False)
            saved_t.append(xt)
            x = self.enc(m.encoder[idx], x, True)
            if idx == 0 and m.freq_emb is not None:
                emb = self.const(('femb', x.shape[-2]), lambda: (m.freq_emb_scale * (
                    m.freq_emb.embedding.weight[:x.shape[-2]].detach().to(
                        device=self.device, dtype=F32) * m.freq_emb.scale)).t()[
                            None, :, :, None].to(x.dtype))
                x = x + emb
            saved.append(x)

        if m.bottom_channels:
            b, c, f, t = x.shape
            x = self.updown(m.channel_upsampler, x.reshape(b, c, f * t)).view(b, -1, f, t)
            xt = self.updown(m.channel_upsampler_t, xt)
        x, xt = self.transformer(x, xt)
        if m.bottom_channels:
            x = self.updown(m.channel_downsampler, x.reshape(b, -1, f * t)).view(b, c, f, t)
            xt = self.updown(m.channel_downsampler_t, xt)

        for idx in range(len(m.decoder)):
            x = self.dec(m.decoder[idx], x, saved.pop(-1), None, True)
            xt = self.dec(m.tdecoder[idx], xt, saved_t.pop(-1), lengths_t.pop(-1), False)

        if self.fp16:
            return spec_out(x, mean, std, xt, meant.view(B), stdt.view(B), S, self.nfft, self.hl)
        nsrc = self.nsrc
        x = x.view(B, nsrc, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        zout = torch.view_as_complex(
            x.view(B, nsrc, -1, 2, Fq, T).permute(0, 1, 2, 4, 5, 3).contiguous())
        x = self.ispec(zout, S)
        xt = xt.view(B, nsrc, -1, S)
        xt = xt * stdt[:, None] + meant[:, None]
        return xt + x


class GraphRunner:
    """CUDA-graph replay of an Engine. A batch of b segments runs on the smallest captured graph
    of at least b segments, zero padded. Graphs of every runner share one memory pool per device:
    they never run concurrently (one stream) and each output is consumed (copied out) before the
    next replay is queued on the same stream. `max_batch` is the largest batch the caller's
    memory budget allows; graphs are captured by `prepare`."""

    _pools: dict = {}

    def __init__(self, engine: Engine, max_batch: int):
        self.engine = engine
        self.max_batch = max_batch
        self.device = engine.device
        self.graphs: dict = {}

    def _pool(self):
        key = self.device
        if key not in GraphRunner._pools:
            GraphRunner._pools[key] = torch.cuda.graph_pool_handle()
        return GraphRunner._pools[key]

    def size(self, b):
        """The captured batch size that runs b segments, or None."""
        sizes = [s for s in self.graphs if s >= b]
        return min(sizes) if sizes else None

    @staticmethod
    def prepare(runners, b):
        """Make sure every runner can run batches of b segments, capturing graphs of b segments
        where needed. All eager warm-ups (lazy weight conversion, kernel autotuning) run before
        the first capture, so that the memory of the graphs is never added to a warm-up's."""
        todo = [r for r in runners if r.size(b) is None]
        if not todo:
            return
        device = todo[0].device
        with torch.cuda.device(device):
            # one stream for all warm-ups: each reuses the blocks the previous one cached
            s = torch.cuda.Stream(device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for r in todo:
                    x = torch.zeros(b, 2, r.engine.S, device=device)
                    for _ in range(2):
                        r.engine(x)
                    del x
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)
            # give the warm-ups' cached blocks back so the graph pool can reuse that memory
            torch.cuda.empty_cache()
            for r in todo:
                x = torch.zeros(b, 2, r.engine.S, device=device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=r._pool()):
                    y = r.engine(x)
                r.graphs[b] = (g, x, y)

    def __call__(self, xb):
        b = xb.shape[0]
        size = self.size(b)
        if size is None:
            GraphRunner.prepare([self], b)
            size = b
        g, x, y = self.graphs[size]
        x[:b].copy_(xb)
        if b < size:
            x[b:].zero_()
        g.replay()
        return y[:b]
