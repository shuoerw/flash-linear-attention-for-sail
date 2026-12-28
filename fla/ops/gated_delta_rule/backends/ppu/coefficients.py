# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.ppu import PPUAIUSharedLayout, PPUMMADistributedLayout
from triton.experimental.gluon.language.ppu.ppu0015 import aiu, async_copy, mma_v2

from fla.ops.gated_delta_rule.backends.ppu.tuning import gdn_autotune


@gluon.jit
def _fp32_mm(a, b, acc, aa: gl.constexpr, bb: gl.constexpr):
    return mma_v2(gl.convert_layout(a, aa), gl.convert_layout(b, bb), acc, input_precision='ieee')


@gluon.jit
def _inverse16(lower, ii, jj, zero, aa: gl.constexpr, bb: gl.constexpr):
    # start with two-row blocks. Each stage doubles the block size without a serial row scan.
    distance = ii[:, None] ^ jj[None, :]
    eye = (distance == 0).to(gl.float32)
    inv = eye - gl.where(distance == 1, lower, 0.)
    for level in gl.static_range(1, 4):
        # the new lower-left block is -inv(B) C inv(A) for diagonal blocks A, B and cross block C.
        cross = gl.where((distance >> level) == 1, -lower, 0.)
        left = _fp32_mm(inv, cross, zero, aa, bb)
        inv = _fp32_mm(left, inv, inv, aa, bb)
    return inv


@gluon.jit
def _load_gates(beta, gp, bos, t0r, t1r, t0c, t1c, hv, T, HV: gl.constexpr):
    b0i = gl.load(beta + (bos + t0r) * HV + hv, mask=t0r < T, other=0)
    b1i = gl.load(beta + (bos + t1r) * HV + hv, mask=t1r < T, other=0)
    g0c = gl.load(gp + (bos + t0c) * HV + hv, mask=t0c < T, other=0)
    g1c = gl.load(gp + (bos + t1c) * HV + hv, mask=t1c < T, other=0)
    g0r = gl.load(gp + (bos + t0r) * HV + hv, mask=t0r < T, other=0)
    g1r = gl.load(gp + (bos + t1r) * HV + hv, mask=t1r < T, other=0)
    return b0i, b1i, g0c, g1c, g0r, g1r


@gdn_autotune(
    configs=[triton.Config({}, num_warps=nw, num_stages=2) for nw in (1, 2)],
    key=['H', 'HV'],
)
@triton.heuristics({'X_LAYOUT': lambda a: PPUAIUSharedLayout.get_default_for(a['num_warps'], [16, 128], 16, 2)})
@gluon.jit(do_not_specialize=['T'])
def _coefficients_kernel(q, k, beta, gp, scores, a, v, w, u, T, cu_seqlens, indices, H: gl.constexpr, HV: gl.constexpr,
                         X_LAYOUT: gl.constexpr):
    ci = gl.program_id(0).to(gl.int64)
    bh = gl.program_id(1).to(gl.int64)
    if a is None:
        ci, bh = ci // HV, bh * HV + ci % HV
    batch, hv = bh // HV, bh % HV
    hk = hv // (HV // H)
    if indices is not None:
        batch = gl.load(indices + ci * 2).to(gl.int64)
        if batch < 0:
            return
        local = gl.load(indices + ci * 2 + 1).to(gl.int64)
        bos = gl.load(cu_seqlens + batch).to(gl.int64)
        T = gl.load(cu_seqlens + batch + 1).to(gl.int64) - bos
        # each sequence owns a contiguous [HV, chunks, ...] coefficient region.
        chunk = (ci - local) * HV + hv * gl.cdiv(T, 32) + local
        ci = local
    else:
        bos = batch * T
        chunk = bh * gl.cdiv(T, 32) + ci
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = PPUMMADistributedLayout(version=[2, 0], warps_per_cta=[1, nw], instr_shape=[16, 16])
    a16: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=2)
    b16: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=2)
    a32: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=1)
    b32: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=1)
    sk0 = gl.allocate_shared_memory(k.dtype.element_ty, [16, 128], X_LAYOUT)
    sk1 = gl.allocate_shared_memory(k.dtype.element_ty, [16, 128], X_LAYOUT)
    sq = gl.allocate_shared_memory(q.dtype.element_ty, [16, 128], X_LAYOUT)
    sv0 = gl.allocate_shared_memory(v.dtype.element_ty, [16, 128], X_LAYOUT)
    sv1 = gl.allocate_shared_memory(v.dtype.element_ty, [16, 128], X_LAYOUT)
    aiu.aiu_load(sk0, k + bos * H * 128, [ci * 32, hk * 128], [T, H * 128])
    aiu.aiu_load(sk1, k + bos * H * 128, [ci * 32 + 16, hk * 128], [T, H * 128])
    aiu.aiu_load(sq, q + bos * H * 128, [ci * 32, hk * 128], [T, H * 128])
    async_copy.commit_group()
    jj = gl.arange(0, 16, layout=gl.SliceLayout(0, mma))
    ii = gl.arange(0, 16, layout=gl.SliceLayout(1, mma))
    t0c, t1c = ci * 32 + jj, ci * 32 + 16 + jj
    t0r, t1r = ci * 32 + ii, ci * 32 + 16 + ii
    # overlap prefill gate reads with Q/K copies and limit live registers during training
    if a is None:
        b0i, b1i, g0c, g1c, g0r, g1r = _load_gates(beta, gp, bos, t0r, t1r, t0c, t1c, hv, T, HV)
    async_copy.wait_group(0)
    gl.barrier()
    c0 = gl.zeros((16, 16), gl.float32, layout=mma)
    gram00 = mma_v2(sk0.load(a16), sk0.permute((1, 0)).load(b16), c0)
    gram11 = mma_v2(sk1.load(a16), sk1.permute((1, 0)).load(b16), c0)
    gram10 = mma_v2(sk1.load(a16), sk0.permute((1, 0)).load(b16), c0)
    if a is not None:
        b0i, b1i, g0c, g1c, g0r, g1r = _load_gates(beta, gp, bos, t0r, t1r, t0c, t1c, hv, T, HV)
    valid00 = (ii[:, None] >= jj[None, :]) & (t0r[:, None] < T)
    valid10 = (t1r[:, None] < T) & (t0c[None, :] < T)
    valid11 = (ii[:, None] >= jj[None, :]) & (t1r[:, None] < T)
    gl.barrier()
    p00 = gl.where(valid00, mma_v2(sq.load(a16), sk0.permute((1, 0)).load(b16), c0), 0.)
    # all warps must finish reading the first query tile before its buffer is reused
    gl.barrier()
    aiu.aiu_load(sv0, v + bos * HV * 128, [ci * 32, hv * 128], [T, HV * 128])
    aiu.aiu_load(sv1, v + bos * HV * 128, [ci * 32 + 16, hv * 128], [T, HV * 128])
    aiu.aiu_load(sq, q + bos * H * 128, [ci * 32 + 16, hk * 128], [T, H * 128])
    async_copy.commit_group()
    d00 = gl.where(valid00, gl.exp2(gl.where(valid00, g0r[:, None] - g0c[None, :], 0.)), 0.)
    d10 = gl.where(valid10, gl.exp2(gl.where(valid10, g1r[:, None] - g0c[None, :], 0.)), 0.)
    d11 = gl.where(valid11, gl.exp2(gl.where(valid11, g1r[:, None] - g1c[None, :], 0.)), 0.)
    strict = ii[:, None] > jj[None, :]
    lower00 = gl.where(strict, (gram00 * d00) * b0i[:, None], 0.)
    lower11 = gl.where(strict, (gram11 * d11) * b1i[:, None], 0.)
    lower10 = (gram10 * d10) * b1i[:, None]
    a00 = _inverse16(lower00, ii, jj, c0, a32, b32)
    a11 = _inverse16(lower11, ii, jj, c0, a32, b32)
    intermediate = _fp32_mm(a11, lower10, c0, a32, b32)
    a10 = -_fp32_mm(intermediate, a00, c0, a32, b32)
    async_copy.wait_group(0)
    gl.barrier()
    p10 = gl.where(valid10, mma_v2(sq.load(a16), sk0.permute((1, 0)).load(b16), c0), 0.)
    p11 = gl.where(valid11, mma_v2(sq.load(a16), sk1.permute((1, 0)).load(b16), c0), 0.)
    # keep the BF16 scores separate from the inverse to preserve cancellation in the residual
    sp = scores + chunk * 32 * 32 + ii[:, None] * 32 + jj[None, :]
    gl.store(sp, p00 * d00)
    gl.store(sp + 16, 0.)
    gl.store(sp + 16 * 32, p10 * d10)
    gl.store(sp + 16 * 32 + 16, p11 * d11)
    if a is not None:
        ap0 = a + ((bos + t0r[:, None]) * HV + hv) * 32 + jj[None, :]
        ap1 = a + ((bos + t1r[:, None]) * HV + hv) * 32 + jj[None, :]
        gl.store(ap0, a00, mask=t0r[:, None] < T)
        gl.store(ap0 + 16, 0., mask=t0r[:, None] < T)
        gl.store(ap1, a10, mask=t1r[:, None] < T)
        gl.store(ap1 + 16, a11, mask=t1r[:, None] < T)

    # accumulate the A10 contribution before A11 to preserve token order
    l00 = gl.convert_layout(a00.to(k.dtype.element_ty), a16)
    l10 = gl.convert_layout(a10.to(k.dtype.element_ty), a16)
    l11 = gl.convert_layout(a11.to(k.dtype.element_ty), a16)
    zero = gl.zeros((16, 128), gl.float32, layout=mma)
    stored: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [1, nw], [1, 0])
    tc = gl.arange(0, 128, layout=gl.SliceLayout(0, stored))
    tr = gl.arange(0, 16, layout=gl.SliceLayout(1, stored)) + ci * 32
    off = ((bos + tr[:, None]) * HV + hv) * 128 + tc[None, :]
    v0 = sv0.load(mma)
    vb0 = gl.convert_layout((v0 * b0i[:, None]).to(v.dtype.element_ty), b16)
    u0 = mma_v2(l00, vb0, zero)
    gl.store(u + off, gl.convert_layout(u0.to(u.dtype.element_ty), stored), mask=tr[:, None] < T)
    v1 = sv1.load(mma)
    vb1 = gl.convert_layout((v1 * b1i[:, None]).to(v.dtype.element_ty), b16)
    u1 = mma_v2(l11, vb1, mma_v2(l10, vb0, zero))
    gl.store(u + off + 16 * HV * 128, gl.convert_layout(u1.to(u.dtype.element_ty), stored), mask=tr[:, None] + 16 < T)
    x0 = sk0.load(mma) * b0i[:, None] * gl.exp2(g0r)[:, None]
    kb0 = gl.convert_layout(x0.to(k.dtype.element_ty), b16)
    w0 = mma_v2(l00, kb0, zero)
    gl.store(w + off, gl.convert_layout(w0.to(w.dtype.element_ty), stored), mask=tr[:, None] < T)
    x1 = sk1.load(mma) * b1i[:, None] * gl.exp2(g1r)[:, None]
    kb1 = gl.convert_layout(x1.to(k.dtype.element_ty), b16)
    w1 = mma_v2(l11, kb1, mma_v2(l10, kb0, zero))
    gl.store(w + off + 16 * HV * 128, gl.convert_layout(w1.to(w.dtype.element_ty), stored), mask=tr[:, None] + 16 < T)
