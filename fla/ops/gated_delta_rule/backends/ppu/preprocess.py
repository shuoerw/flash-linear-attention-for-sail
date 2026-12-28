# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.gated_delta_rule.backends.ppu.tuning import gdn_autotune
from fla.ops.utils import prepare_chunk_indices_static
from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus

MAX_PLAN_SEQUENCES = 256


@triton.jit
def _clear_output_suffix(output, end, T, pid, HV: tl.constexpr):
    start = end * HV * 128 + pid * 1024
    for base in range(start, T.to(tl.int64) * HV * 128, 128 * 1024):
        pos = base + tl.arange(0, 1024)
        tl.store(output + pos, 0, mask=pos < T.to(tl.int64) * HV * 128)


@triton.jit(do_not_specialize=['T'])
def _validate_metadata_kernel(cu, indices, available, output, token_slots, gates, N, T, S,
                              SINGLE_TOKEN: tl.constexpr, SMALL: tl.constexpr, BLOCK: tl.constexpr, HV: tl.constexpr,
                              INLINE_PADDING: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    if output is not None:
        # valid rows are written by the recurrent kernel. Clear only unused graph capacity.
        first = tl.cdiv(N, BLOCK)
        if gates is not None:
            # gate preparation reads only raw inputs and can run concurrently with validation.
            gate_start = first if INLINE_PADDING else first + 128
            if pid >= gate_start:
                g, beta, A_log, dt_bias, decay, weight = gates
                pos = (pid - gate_start) * 128 + tl.arange(0, 128)
                hv = pos % HV
                mask = pos < T.to(tl.int64) * HV
                raw = tl.load(g + pos, mask, 0).to(tl.float32) + tl.load(dt_bias + hv).to(tl.float32)
                tl.store(decay + pos, exp(-exp(tl.load(A_log + hv)) * softplus(raw)), mask)
                tl.store(weight + pos, tl.sigmoid(tl.load(beta + pos, mask, 0).to(tl.float32)), mask)
                return
        if not INLINE_PADDING and pid >= first:
            end = tl.minimum(T, tl.maximum(0, tl.load(cu + N).to(tl.int64)))
            if token_slots is not None:
                for offset in range(end + (pid - first) * 128, T, 128 * 128):
                    rows = offset + tl.arange(0, 128)
                    tl.store(token_slots + rows, -1, mask=rows < T)
            _clear_output_suffix(output, end, T, pid - first, HV)
            return
    i = pid * BLOCK + tl.arange(0, BLOCK)
    bos = tl.load(cu + i, mask=i < N, other=0).to(tl.int64)
    eos = tl.load(cu + i + 1, mask=i < N, other=0).to(tl.int64)
    valid = (bos >= 0) & (bos <= eos) & (eos <= T) & ((i > 0) | (bos == 0))
    if SINGLE_TOKEN:
        valid = valid & (eos - bos <= 1)
    if indices is not None:
        slot = tl.load(indices + i, mask=i < N, other=0).to(tl.int64)
        active = eos > bos
        valid = valid & (~active | ((slot >= 0) & (slot < S)))
        if token_slots is not None and not INLINE_PADDING:
            # one token per active request makes bos a unique, compact token index.
            tl.store(token_slots + tl.where(valid & active, bos, 0), slot, mask=valid & active)
        if SMALL:
            # within one block, detect duplicate active slots without allocating a pool-sized map.
            key = tl.where(active, slot, -1)
            duplicate = (key[:, None] == key[None, :]) & (i[:, None] < i[None, :])
            valid = valid & (~active | (tl.max(duplicate.to(tl.int32), 1) == 0))
        else:
            owner = tl.atomic_xchg(available + tl.where(valid & active, slot, 0), 0, mask=valid & active, sem='relaxed')
            valid = valid & (~active | (owner != 0))
    ok = tl.min(valid.to(tl.int32), axis=0)
    if SMALL:
        tl.store(available, ok)
        if INLINE_PADDING:
            if ok != 0:
                end = tl.load(cu + N)
                tl.store(token_slots + tl.where(active, bos, 0), slot, mask=active)
                tl.store(token_slots + i, -1, mask=(i >= end) & (i < T))
    elif ok == 0:
        tl.atomic_xchg(available + S, 0, sem='relaxed')


def validate_metadata(
    cu, length, indices=None, pool_size=0, single_token=False, output=None, *, gates=None, inline_padding=False,
):
    """Validate offsets and active slot ownership on every call, including graph replays."""
    sequences = len(cu) - 1
    # larger batches share an atomic ownership map across blocks.
    small = sequences <= 64
    block = max(16, triton.next_power_of_2(sequences)) if small else 128
    if small:
        available = torch.empty(1, device=cu.device, dtype=torch.int32)
    else:
        available = torch.ones(pool_size + 1, device=cu.device, dtype=torch.int32)
    # the value-major single-step kernel schedules packed tokens directly, including padded graphs.
    compact = single_token and (length < sequences or gates is not None)
    token_slots = indices.new_empty(length) if compact else None
    HV = output.shape[2] if output is not None else 0
    programs = triton.cdiv(sequences, block)
    if output is not None and not inline_padding:
        programs += 128
    if gates is not None:
        programs += triton.cdiv(length * HV, 128)
    _validate_metadata_kernel[(programs,)](
        cu, indices, available, output, token_slots, gates, sequences, length, pool_size, single_token, small, block, HV,
        inline_padding, num_warps=8 if inline_padding else 4,
    )
    message = 'invalid sequence offsets'
    if indices is not None:
        message += ', step bound or non-unique/out-of-range active state indices'
    if torch.cuda.is_current_stream_capturing():
        torch._assert_async(available[-1], message)
    elif not available[-1].item():
        raise ValueError(message)
    return token_slots


@triton.jit(do_not_specialize=['T'])
def _packed_plan_kernel(cu, indices, offsets, order, output, N, T, capacity, HV: tl.constexpr, BLOCK: tl.constexpr):
    seq = tl.program_id(0).to(tl.int64)
    if seq >= N:
        end = tl.maximum(0, tl.load(cu + N).to(tl.int64))
        _clear_output_suffix(output, end, T, seq - N, HV)
        return
    # each program writes one sequence's rows. The final program also fills unused rows with sentinels.
    i = tl.arange(0, BLOCK).to(tl.int64)
    mask = i < N if order is not None else i <= seq
    begin = tl.load(cu + i, mask=mask, other=0).to(tl.int64)
    end = tl.load(cu + i + 1, mask=mask, other=0).to(tl.int64)
    counts = tl.cdiv(end - begin, 32)
    first = tl.sum(tl.where(i < seq, counts, 0), axis=0)
    if order is not None:
        # rank longer scans first. Break ties by sequence ID so every rank has exactly one writer.
        size = tl.sum(tl.where(i == seq, counts, 0), axis=0)
        before = (counts > size) | ((counts == size) & (i < seq))
        rank = tl.sum(before.to(tl.int32), axis=0)
        tl.store(order + rank, seq)
        last = first + size
    else:
        last = tl.sum(counts, axis=0)
    tl.store(offsets + seq, first)
    limit = tl.where(seq == N - 1, capacity, last)
    for base in range(first, limit, 128):
        rows = base + tl.arange(0, 128)
        tl.store(indices + 2 * rows, tl.where(rows < last, seq, -1), mask=rows < limit)
        tl.store(indices + 2 * rows + 1, rows - first, mask=rows < limit)


def prepare_packed(cu_seqlens, output, capacity, order=None):
    sequences = len(cu_seqlens) - 1
    if sequences > MAX_PLAN_SEQUENCES:
        output.zero_()
        return prepare_chunk_indices_static(cu_seqlens, chunk_size=32, nt_max=capacity)
    indices = cu_seqlens.new_empty((capacity, 2))
    offsets = cu_seqlens.new_empty(sequences)
    _packed_plan_kernel[(sequences + 128,)](
        cu_seqlens, indices, offsets, order, output, sequences, output.shape[1], capacity, output.shape[2],
        BLOCK=max(32, triton.next_power_of_2(sequences)), num_warps=4,
    )
    return indices, offsets


@gdn_autotune(
    configs=[triton.Config({}, num_warps=w, num_stages=2) for w in (4, 8)],
    key=['H', 'HV'],
)
@triton.jit(do_not_specialize=['T'])
def _preprocess_kernel(q, k, g, qn, kn, qr, kr, gp, T, H: tl.constexpr, HV: tl.constexpr, cu_seqlens=None, indices=None):
    ci = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    if qr is None:
        ci, bh = ci // H, bh * H + ci % H
    batch, head = bh // H, bh % H
    if indices is not None:
        batch = tl.load(indices + ci * 2).to(tl.int64)
        if batch < 0:
            return
        ci = tl.load(indices + ci * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + batch).to(tl.int64)
        T = tl.load(cu_seqlens + batch + 1).to(tl.int64) - bos
    else:
        bos = batch * T
    tt = ci * 32 + tl.arange(0, 32)
    kk = tl.arange(0, 128)
    offsets = ((bos + tt[:, None]) * H + head) * 128 + kk[None, :]
    qv = tl.load(q + offsets, mask=tt[:, None] < T, other=0).to(tl.float32)
    qrs = 1. / tl.sqrt(tl.sum(qv * qv, axis=1) + 1e-6)
    tl.store(qn + offsets, qv * qrs[:, None], mask=tt[:, None] < T)
    if qr is not None:
        tl.store(qr + (bos + tt) * H + head, qrs, mask=tt < T)
    kv = tl.load(k + offsets, mask=tt[:, None] < T, other=0).to(tl.float32)
    krs = 1. / tl.sqrt(tl.sum(kv * kv, axis=1) + 1e-6)
    tl.store(kn + offsets, kv * krs[:, None], mask=tt[:, None] < T)
    if kr is not None:
        tl.store(kr + (bos + tt) * H + head, krs, mask=tt < T)
    G: tl.constexpr = HV // H
    group = tl.arange(0, 2 if G == 2 else 4)
    gates = tl.load(g + (bos + tt[:, None]) * HV + head * G + group[None, :],
                    mask=(tt[:, None] < T) & (group[None, :] < G), other=0)
    prefixes = tl.cumsum(gates, axis=0) * 1.4426950408889634
    tl.store(gp + (bos + tt[:, None]) * HV + head * G + group[None, :], prefixes,
             mask=(tt[:, None] < T) & (group[None, :] < G))


def preprocess(q, k, g, cu_seqlens=None, indices=None, save_norms=True):
    batch, length, heads, _ = q.shape
    hv = g.shape[2]
    assert hv in (2 * heads, 3 * heads)
    qn, kn = torch.empty_like(q), torch.empty_like(k)
    qr = kr = None
    if save_norms:
        qr = torch.empty((batch * length * heads,), device=q.device, dtype=torch.float32)
        kr = torch.empty_like(qr)
    gp = torch.empty_like(g)
    nt = triton.cdiv(length, 32) if indices is None else len(indices)
    grid = (nt, batch * heads) if save_norms else (nt * heads, batch)
    _preprocess_kernel[grid](
        q, k, g, qn, kn, qr, kr, gp, length, heads, hv, cu_seqlens=cu_seqlens, indices=indices,
    )
    return qn, qr, kn, kr, gp
