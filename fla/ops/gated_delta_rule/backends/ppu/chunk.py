# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from contextlib import nullcontext

import torch
import triton

from fla.ops.gated_delta_rule.backends.ppu.coefficients import _coefficients_kernel
from fla.ops.gated_delta_rule.backends.ppu.epilogue import _grouped_norm_bwd_kernel
from fla.ops.gated_delta_rule.backends.ppu.preprocess import (
    MAX_PLAN_SEQUENCES,
    prepare_packed,
    preprocess,
    validate_metadata,
)
from fla.ops.gated_delta_rule.backends.ppu.reverse import _rebuild_kernel, _reverse_kernel
from fla.ops.gated_delta_rule.backends.ppu.state import _state_kernel
from fla.ops.gated_delta_rule.backends.ppu.tail import _chunk_bwd_kernel
from fla.ops.gated_delta_rule.backends.ppu.wy import _prepare_wy_kernel, _wy_bwd_kernel
from fla.ops.utils import chunk_local_cumsum
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

_MIN_PARALLEL_TOKENS = 1024


def _forward(q, k, v, g, beta, h0, scale, final, training, cu_seqlens=None, state_indices=None, state_v_first=False):
    batch, length, heads, _ = q.shape
    hv = v.shape[2]
    nt = triton.cdiv(length, 32)
    output = torch.empty_like(v)
    sequences = batch
    indices = offsets = order = None
    if cu_seqlens is not None:
        sequences = len(cu_seqlens) - 1
        # each boundary can split one chunk, even when the packed length is aligned
        nt = min(length, nt + sequences - 1)
        if state_indices is not None and 1 < sequences <= MAX_PLAN_SEQUENCES:
            order = cu_seqlens.new_empty(sequences)
        indices, offsets = prepare_packed(cu_seqlens, output, nt, order)
    q, qr, k, kr, g = preprocess(q, k, g, cu_seqlens=cu_seqlens, indices=indices, save_norms=training)
    scores = torch.empty((batch, hv, nt, 32, 32), device=q.device, dtype=q.dtype)
    a = torch.empty((batch, length, hv, 32), device=q.device, dtype=q.dtype) if training else None
    ht = h0 if state_indices is not None else None
    if final and ht is None:
        ht = torch.empty((sequences, hv, 128, 128), device=q.device, dtype=torch.float32)
    w, u = torch.empty_like(v), torch.empty_like(v)
    # adjacent prefill programs reuse normalized Q/K across value heads
    grid = (nt, batch * hv) if training else (nt * hv, batch)
    _coefficients_kernel[grid](
        q=q,
        k=k,
        beta=beta,
        gp=g,
        scores=scores,
        a=a,
        v=v,
        w=w,
        u=u,
        T=length,
        cu_seqlens=cu_seqlens,
        indices=indices,
        H=heads,
        HV=hv,
    )
    _state_kernel[lambda meta: (128 // meta['BV'] * sequences * hv,)](
        q=q,
        k=k,
        u=u,
        gp=g,
        w=w,
        scores=scores,
        h0=h0,
        output=output,
        ht=ht,
        cu_seqlens=cu_seqlens,
        offsets=offsets,
        state_indices=state_indices,
        order=order,
        STATE_V_FIRST=state_v_first,
        scale=scale,
        T=length,
        B=sequences,
        TRAINING=training,
        FULL_CHUNKS=not training and cu_seqlens is None and length % 32 == 0,
        H=heads,
        HV=hv,
    )
    return output, ht, q, qr, k, kr, g, a


def _backward(q, qr, k, kr, v, g, beta, a, h0, do, dht, scale):
    batch, length, heads, _ = q.shape
    hv = v.shape[2]
    nt = triton.cdiv(length, 32)
    w, u, dv = torch.empty_like(v), torch.empty_like(v), torch.empty_like(do)
    _prepare_wy_kernel[(nt * hv, batch)](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A=a,
        do=do,
        w=w,
        u=u,
        dv=dv,
        scale=scale,
        T=length,
        H=heads,
        HV=hv,
        num_warps=4,
        num_stages=2,
    )
    dh = q.new_empty(batch, nt, hv, 128, 128)
    dh0 = torch.empty_like(h0, dtype=torch.float32) if h0 is not None else None
    dv2 = torch.empty_like(dv)
    # avoid stream setup for short eager calls
    side = None
    if batch * length >= _MIN_PARALLEL_TOKENS or torch.cuda.is_current_stream_capturing():
        # join before releasing shared inputs or consuming reverse-scan outputs
        main = torch.cuda.current_stream(q.device)
        side = torch.cuda.Stream(device=q.device)
        side.wait_stream(main)
    try:
        with torch.cuda.stream(side) if side is not None else nullcontext():
            _reverse_kernel[lambda meta: (triton.cdiv(128, meta['BV']), batch * hv)](
                q=q,
                k=k,
                w=w,
                g=g,
                dht=dht,
                dh0=dh0,
                do=do,
                dh=dh,
                dv=dv,
                dv2=dv2,
                scale=scale,
                T=length,
                B=batch,
                H=heads,
                HV=hv,
                BT=32,
            )
        h, v_new = torch.empty_like(dh), torch.empty_like(v)
        block_v = 64
        _rebuild_kernel[(128 // block_v, batch * hv)](
            k=k,
            w=w,
            u=u,
            g=g,
            h0=h0,
            h=h,
            v_new=v_new,
            T=length,
            H=heads,
            HV=hv,
            BV=block_v,
            num_warps=4,
            num_stages=2,
        )
    finally:
        if side is not None:
            main.wait_stream(side)
    del u, dv, w
    dq0, dk0, dw = torch.empty_like(v), torch.empty_like(v), torch.empty_like(v)
    dg = torch.empty_like(g)
    _chunk_bwd_kernel[(nt, batch * hv)](
        q=q,
        k=k,
        v=v_new,
        g=g,
        h=h,
        do=do,
        dh=dh,
        dq=dq0,
        dk=dk0,
        dw=dw,
        dv=dv2,
        dg=dg,
        scale=scale,
        T=length,
        H=heads,
        HV=hv,
        SINGLE_TAIL=length % 32 == 1,
        num_warps=8,
        num_stages=2,
    )
    del h, dh, v_new
    dk1, dv_out = torch.empty_like(v), torch.empty_like(v)
    db, dg1 = torch.empty_like(beta), torch.empty_like(g)
    _wy_bwd_kernel[(nt, batch * hv)](
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=a,
        dw=dw,
        du=dv2,
        dk=dk1,
        dv=dv_out,
        db=db,
        dg=dg1,
        T=length,
        H=heads,
        HV=hv,
    )
    del dw, dv2
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    rows = batch * length * heads
    _grouped_norm_bwd_kernel[(triton.cdiv(rows, 16),)](
        y=q,
        rstd=qr,
        d0=dq0,
        d1=None,
        dx=dq,
        rows=rows,
        G=hv // heads,
        BT=16,
        num_warps=4,
    )
    _grouped_norm_bwd_kernel[(triton.cdiv(rows, 16),)](
        y=k,
        rstd=kr,
        d0=dk0,
        d1=dk1,
        dx=dk,
        rows=rows,
        G=hv // heads,
        BT=16,
        num_warps=4,
    )
    dg.add_(dg1)
    dg = chunk_local_cumsum(dg, chunk_size=32, reverse=True)
    return dq, dk, dv_out, dg, db, dh0


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, h0, scale, final):
        output, ht, q, qr, k, kr, g, a = _forward(q, k, v, g, beta, h0, scale, final, training=True)
        ctx.save_for_backward(q, qr, k, kr, v, g, beta, a, h0)
        ctx.scale = scale
        return output, ht

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        gradients = _backward(*ctx.saved_tensors, do=do, dht=dht, scale=ctx.scale)
        return (*gradients, None, None)


def chunk_gated_delta_rule(
    q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None, state_v_first=False,
):
    """Run the selected PPU backend after public dispatch has validated the input contract."""
    scale = 128 ** -0.5 if scale is None else scale
    tensors = (q, k, v, g, beta) + (() if initial_state is None else (initial_state,))
    if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
        if cu_seqlens is not None or state_v_first:
            raise ValueError('PPU training requires dense inputs and key-first state. Use the public GDN operator for fallback.')
        return ChunkGatedDeltaRuleFunction.apply(q, k, v, g, beta, initial_state, scale, output_final_state)
    with torch.cuda.device(q.device):
        if cu_seqlens is not None:
            validate_metadata(cu_seqlens, q.shape[1])
        return _forward(
            q, k, v, g, beta, initial_state, scale, output_final_state,
            training=False, cu_seqlens=cu_seqlens, state_v_first=state_v_first,
        )[:2]
