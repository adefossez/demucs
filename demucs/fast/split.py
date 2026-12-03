# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The segment plan of `demucs.apply.apply_model` and a batched, streaming overlap-add.

For one sub-model and one shift, apply_model cuts the (shifted) signal into segments with
`range(0, length, stride)`, centre-pads each one with its neighbouring samples (zeros outside the
signal) to the segment length, runs the model (which right-pads with zeros to its training
length and crops back), centre-trims the output, weights it with a triangular window and divides
by the summed weights. `plan` reproduces that plan exactly, `run_pass` executes it on batches of
segments.

Streaming: batches are processed in time order. Each batch's overlap-add region is normalised by
its exact summed weights (which include the neighbouring segments) and every sample is written
to the destination as soon as no later segment touches it, so no full-length weight buffer or
padded copy of the input is needed, and the destination may live in host memory (written through
pinned staging buffers while the GPU works on the next batch).
"""
import math
import typing as tp

import torch


class Segment(tp.NamedTuple):
    offset: int  # position in the shifted signal, as apply_model's `segment_offset`
    length: int  # number of output samples kept
    start: int   # first sample of the model input chunk, in coordinates of the unshifted mix
    trim: int    # where the kept samples start in the chunk


def plan(length: int, segment_length: int, overlap: float, split: bool,
         shift_offset: tp.Optional[int], max_shift: int, error_msg: str = ''):
    """Segments of one apply_model pass over a mix of `length` samples.

    shift_offset: None without shifts, else the offset drawn by apply_model
    (random.randint(0, max_shift)). Returns (segments, crop): the output of the pass is the
    overlap-add of the segments (in shifted coordinates) from position `crop` on.
    """
    if shift_offset is None:
        shifted_length, base, crop = length, 0, 0
    else:
        # apply_model pads the mix with max_shift zeros on both sides and takes
        # padded[offset:offset + length + max_shift - offset]
        shifted_length = length + max_shift - shift_offset
        base = shift_offset - max_shift  # shifted position 0 == mix position base
        crop = max_shift - shift_offset
    if split:
        stride = int((1 - overlap) * segment_length)
        offsets: tp.Iterable[int] = range(0, shifted_length, stride)
    else:
        if shifted_length > segment_length:
            raise ValueError(error_msg or f"Input of {shifted_length} samples is longer than "
                             f"the segment ({segment_length} samples): use split=True.")
        offsets = [0]
    segs = []
    for off in offsets:
        n = min(shifted_length - off, segment_length)
        delta = segment_length - n
        segs.append(Segment(off, n, base + off - delta // 2, delta // 2))
    return segs, crop


def ola_weight(segment_length: int, transition_power: float, device) -> torch.Tensor:
    """The triangular overlap-add weight of apply_model."""
    weight = torch.cat([torch.arange(1, segment_length // 2 + 1, device=device),
                        torch.arange(segment_length - segment_length // 2, 0, -1, device=device)])
    return (weight / weight.max())**transition_power


class Buffers:
    """Working buffers reused by all passes of one call (pinned host memory for the transfers
    from and to host tensors)."""

    def __init__(self):
        self._bufs: tp.Dict[tp.Any, torch.Tensor] = {}

    def get(self, name, shape, device) -> torch.Tensor:
        numel = math.prod(shape)
        t = self._bufs.get(name)
        if t is None or t.numel() < numel:
            self._bufs.pop(name, None)
            if device is None:
                t = torch.empty(numel, pin_memory=True)
            else:
                t = torch.empty(numel, device=device)
            self._bufs[name] = t
        return t[:numel].view(shape)


def _gather(mix, segs, segment_length, out):
    """Model inputs (len(segs), C, model_length) into `out`: each segment's chunk of
    `segment_length` samples (zeros outside the mix), right-padded with zeros up to the model
    length."""
    N = mix.shape[-1]
    out = out[:len(segs)]
    for k, sg in enumerate(segs):
        a, b = max(0, sg.start), min(N, sg.start + segment_length)
        dst = out[k]
        if b > a:
            dst[:, a - sg.start:b - sg.start].copy_(mix[:, a:b])
            dst[:, :a - sg.start].zero_()
            dst[:, b - sg.start:].zero_()
        else:
            dst.zero_()
    return out


class _Event:
    """A CUDA event recorded on the current stream of `device` (nothing on the CPU)."""

    def __init__(self, device: torch.device):
        self.ev = None
        if device.type == 'cuda':
            self.ev = torch.cuda.Event()
            self.ev.record(torch.cuda.current_stream(device))

    def synchronize(self):
        if self.ev is not None:
            self.ev.synchronize()


def run_pass(run: tp.Callable[[torch.Tensor], torch.Tensor], mix: torch.Tensor,
             dest: torch.Tensor, segs: tp.List[Segment], crop: int, model_length: int,
             segment_length: int, weight: tp.Optional[torch.Tensor], batch_size: int,
             sources: tp.List[int], scale: tp.List[float], device: torch.device,
             buffers: Buffers,
             on_batch: tp.Optional[tp.Callable[[tp.List[Segment], str], None]] = None):
    """dest[sources[k]] += scale[k] * (overlap-add of the model outputs for that source).

    run: (b, C, model_length) on `device` -> (b, nsrc, C, model_length); mix: (C, N) on `device`
    or on the CPU; dest: (nsrc, C, N) on `device` or on the CPU; weight: the overlap-add
    weight (None: no weighting, for split=False). on_batch(segments, state) is called with
    state 'start' before a batch is queued and 'end' once its results are complete.
    """
    C, N = mix.shape
    n = len(segs)
    host_in = mix.device.type == 'cpu' and device.type != 'cpu'
    host_out = dest.device.type == 'cpu' and device.type != 'cpu'
    rows = len(sources)
    sel: tp.Any = slice(None) if sources == list(range(dest.shape[0])) else sources
    src_idx = torch.tensor(sources, device=device)
    scale_t = torch.tensor(scale, device=device, dtype=torch.float32)[:, None, None]
    unit = all(s == 1 for s in scale)
    stride_max = max([segs[i + 1].offset - segs[i].offset for i in range(n - 1)] + [1])
    reach = -(-segment_length // stride_max)  # neighbours that can overlap a segment
    max_len = batch_size * stride_max + segment_length
    in_evs: tp.List[tp.Optional[_Event]] = [None, None]
    out_pending: tp.List[tp.Tuple[_Event, torch.Tensor, int, int]] = []
    in_flight: tp.List[tp.Tuple[_Event, tp.List[Segment]]] = []

    def drain_out(keep):
        while len(out_pending) > keep:
            ev, buf, a, b = out_pending.pop(0)
            ev.synchronize()
            dest[sel, :, a:b] += buf

    carry = None
    for i, i0 in enumerate(range(0, n, batch_size)):
        i1 = min(n, i0 + batch_size)
        chunk = segs[i0:i1]
        if on_batch is not None:
            on_batch(chunk, 'start')
        if host_in:
            ev_in = in_evs[i % 2]
            if ev_in is not None:
                ev_in.synchronize()  # the upload that last used this buffer has finished
            buf = buffers.get(('in', i % 2), (batch_size, C, model_length), None)
            xb = _gather(mix, chunk, segment_length, buf).to(device, non_blocking=True)
            in_evs[i % 2] = _Event(device)
        else:
            buf = buffers.get('in', (batch_size, C, model_length), device)
            xb = _gather(mix, chunk, segment_length, buf)
        yb = run(xb)
        if sources != list(range(yb.shape[1])):
            yb = yb.index_select(1, src_idx)
        R0 = chunk[0].offset
        R1 = chunk[-1].offset + chunk[-1].length
        acc = torch.zeros(rows, C, R1 - R0, device=device)
        for k, sg in enumerate(chunk):
            y = yb[k, ..., sg.trim:sg.trim + sg.length]
            if weight is not None:
                y = weight[:sg.length] * y
            acc[..., sg.offset - R0:sg.offset - R0 + sg.length] += y
        if weight is not None:
            sw = torch.zeros(R1 - R0, device=device)
            for j in range(max(0, i0 - reach), min(n, i1 + reach)):
                o, ln = segs[j].offset, segs[j].length
                a, b = max(o, R0), min(o + ln, R1)
                if b > a:
                    sw[a - R0:b - R0] += weight[a - o:b - o]
            acc /= sw
        if carry is not None:
            acc[..., :carry.shape[-1]] += carry
        fin = segs[i1].offset if i1 < n else R1
        a, b = max(R0, crop), min(fin, crop + N)
        if b > a:
            val = acc[..., a - R0:b - R0]
            if not unit:
                val = val * scale_t
            if host_out:
                # contiguous pinned staging buffer, so the device-to-host copy is asynchronous
                st = buffers.get(('out', i % 2), (rows * C * max_len,), None)
                st = st[:rows * C * (b - a)].view(rows, C, b - a)
                drain_out(keep=1)  # the copy that last used this buffer has been consumed
                st.copy_(val, non_blocking=True)
                out_pending.append((_Event(device), st, a - crop, b - crop))
            else:
                dest[sel, :, a - crop:b - crop] += val.to(dest.device)
        carry = acc[..., fin - R0:]
        in_flight.append((_Event(device), chunk))
        # at most two batches in flight: bounds memory and keeps callbacks/progress honest
        while len(in_flight) > 1:
            ev_done, done = in_flight.pop(0)
            ev_done.synchronize()
            if on_batch is not None:
                on_batch(done, 'end')
    for ev_done, done in in_flight:
        ev_done.synchronize()
        if on_batch is not None:
            on_batch(done, 'end')
    drain_out(keep=0)
