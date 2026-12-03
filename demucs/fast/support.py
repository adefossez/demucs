# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Which models, devices and inputs the fast path supports. Everything else falls back to
`demucs.apply.apply_model` with a warning."""
import importlib.util
import typing as tp

import torch
from torch import nn
from torch.nn import functional as F

from ..demucs import DConv
from ..hdemucs import HDecLayer, HEncLayer
from ..htdemucs import HTDemucs
from ..transformer import (CrossTransformerEncoder, CrossTransformerEncoderLayer, LayerScale,
                           MyGroupNorm, MyTransformerEncoderLayer)


def _check_dconv(d) -> tp.Optional[str]:
    if not isinstance(d, DConv):
        return "every encoder/decoder layer needs a DConv branch"
    for layer in d.layers:
        mods = list(layer.children())
        if len(mods) != 7:
            return "DConv branches with LSTM or attention are not supported"
        c1, n1, act, c2, n2, glu, ls = mods
        ok = (isinstance(c1, nn.Conv1d) and c1.kernel_size == (3,)
              and c1.padding == (c1.dilation[0],) and c1.stride == (1,) and c1.groups == 1
              and c1.bias is not None and c1.out_channels <= 64
              and isinstance(n1, nn.GroupNorm) and n1.num_groups == 1 and n1.affine
              and isinstance(act, nn.GELU) and act.approximate == 'none'
              and isinstance(c2, nn.Conv1d) and c2.kernel_size == (1,) and c2.bias is not None
              and c2.out_channels == 2 * c1.in_channels
              and isinstance(n2, nn.GroupNorm) and n2.num_groups == 1 and n2.affine
              and isinstance(glu, nn.GLU) and glu.dim == 1
              and isinstance(ls, LayerScale) and not ls.channel_last)
        if not ok:
            return "unsupported DConv configuration (only the HTDemucs default is supported)"
    return None


def _conv_ok(c, transposed: bool) -> bool:
    two_d = isinstance(c, (nn.Conv2d, nn.ConvTranspose2d))
    if (c.bias is None or c.groups != 1 or c.padding_mode != 'zeros'
            or any(d != 1 for d in c.dilation) or (two_d and c.stride[1] != 1)):
        return False
    if transposed:
        return (c.kernel_size[0] % c.stride[0] == 0 and all(p == 0 for p in c.padding)
                and all(p == 0 for p in c.output_padding)
                and (not two_d or c.kernel_size[1] == 1))
    return True


def _check_layer(L, enc: bool) -> tp.Optional[str]:
    if type(L) is not (HEncLayer if enc else HDecLayer):
        return "multi-frequency (MultiWrap) layers are not supported"
    if L.empty:
        return "merged time/frequency layers are not supported"
    if L.rewrite is None:
        return "layers without the rewrite conv are not supported"
    if not (isinstance(L.norm1, nn.Identity) and isinstance(L.norm2, nn.Identity)):
        return "GroupNorm inside encoder/decoder layers is not supported"
    convs = [(L.conv, False), (L.rewrite, False)] if enc else [(L.rewrite, False),
                                                               (L.conv_tr, True)]
    if not all(_conv_ok(c, tr) for c, tr in convs):
        return "unsupported encoder/decoder convolution"
    return _check_dconv(L.dconv)


def _check_transformer(T) -> tp.Optional[str]:
    if not isinstance(T, CrossTransformerEncoder):
        return "a cross-domain transformer is required"
    if T.emb != 'sin' or T.sin_random_shift != 0:
        return "only the sinusoidal time embedding without random shift is supported"
    if not (isinstance(T.norm_in, nn.LayerNorm) and isinstance(T.norm_in_t, nn.LayerNorm)):
        return "only LayerNorm transformer input norms are supported"
    if len(T.layers) != T.num_layers or len(T.layers_t) != T.num_layers:
        return "unsupported transformer layout"
    for i in range(T.num_layers):
        cross = i % 2 != T.classic_parity
        for L in (T.layers[i], T.layers_t[i]):
            if type(L) is not (CrossTransformerEncoderLayer if cross
                               else MyTransformerEncoderLayer):
                return "unsupported transformer layer type"
            norms = [L.norm1, L.norm2] + ([L.norm3] if cross else [])
            attn = L.cross_attn if cross else L.self_attn
            norm_out = getattr(L, 'norm_out', None)
            ok = (L.norm_first and not getattr(L, 'sparse', False)
                  and all(type(n) is nn.LayerNorm for n in norms)
                  and isinstance(norm_out, MyGroupNorm)
                  and norm_out.num_groups == 1 and norm_out.affine
                  and isinstance(L.gamma_1, LayerScale) and isinstance(L.gamma_2, LayerScale)
                  and L.activation is F.gelu
                  and isinstance(attn, nn.MultiheadAttention) and attn.batch_first
                  and attn.in_proj_weight is not None and attn.in_proj_bias is not None
                  and attn.bias_k is None and not attn.add_zero_attn
                  and attn.out_proj.bias is not None
                  and L.linear1.bias is not None and L.linear2.bias is not None)
            if not ok:
                return "unsupported transformer layer configuration"
    return None


def check_model(model) -> tp.Optional[str]:
    """None if the fast path supports this sub-model, else the reason why not."""
    if not isinstance(model, HTDemucs):
        return f"{type(model).__name__} models are not supported (only HTDemucs)"
    m = model
    if not m.cac:
        return "only complex-as-channels (cac=True) models are supported, no Wiener filtering"
    if m.audio_channels != 2:
        return "only stereo models are supported"
    if m.nfft != 4096 or m.hop_length != m.nfft // 4:
        return "only nfft=4096 is supported"
    if not m.use_train_segment:
        return "only models with use_train_segment=True are supported"
    if m.crosstransformer is None:
        return "models without the cross-domain transformer are not supported"
    if not (len(m.encoder) == len(m.tencoder) == len(m.decoder) == len(m.tdecoder)):
        return "merged time/frequency layers are not supported"
    for L in m.encoder:
        reason = _check_layer(L, True)
        if reason:
            return reason
    for L in m.tencoder:
        reason = _check_layer(L, True)
        if reason:
            return reason
    for L in list(m.decoder) + list(m.tdecoder):
        reason = _check_layer(L, False)
        if reason:
            return reason
    reason = _check_transformer(m.crosstransformer)
    if reason:
        return reason
    if any(p.dtype != torch.float32 for p in m.parameters()):
        return "only float32 model weights are supported"
    return None


def check_device(device: torch.device) -> tp.Optional[str]:
    """None if the fast path can run on `device`, else the reason why not."""
    if device.type != 'cuda':
        return f"device '{device}' is not a CUDA GPU"
    if getattr(torch.version, 'hip', None):
        return "only NVIDIA CUDA GPUs are supported"
    if importlib.util.find_spec('triton') is None:
        return "Triton is not installed (pip install triton)"
    if torch.cuda.get_device_capability(device) < (7, 5):
        return "a GPU of compute capability 7.5 or higher is required"
    return None
