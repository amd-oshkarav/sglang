"""Prefill-sized HC site on HIP, with no normed copy of the residual in memory.

The stock prefill site writes ``hc_norm(h)`` ([rows, HC * HS]) in its combine,
and reads it in the down projection, the up-projection mix and the next
combine's inject gate. Here:

- ``hc_prefill_mix``: one batched BLAS GEMM runs the down projection and the
  inject logits on ``h`` itself, one branch per batch, with ``1 + norm_w``
  folded into the weight (``fold_down_weight``). A small kernel scales each
  branch by its rstd, sums the branches, and applies the SiLU. A second kernel
  runs the up projection, the sigmoid gate and the branch mean, and norms ``h``
  on load.
- ``hc_prefill_combine``: ``h + 2 sigmoid(logit / HC) * y`` per branch, and the
  per-branch sum of squares of that BF16 result, which the next site's mix reads
  instead of a norm pass.

The down projection rounds ``w_down * (1 + norm_w)`` and the per-branch partial
sums to BF16, where the stock path rounds the normed input; both are one BF16
rounding of the same product. The accumulators and logits stay in FP32.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

# The inject rows ride in the down GEMM, padded to the smallest MFMA N.
_INJ_N = 16


@triton.jit
def _hc_prefill_reduce_kernel(
    part,
    x,
    sumsq,
    act,
    logits,
    rstd,
    n_rows,
    s_x,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    R: tl.constexpr,
    RP: tl.constexpr,
    INJ_N: tl.constexpr,
    HAS_SUMSQ: tl.constexpr,
    HAS_INJ: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """part [HC, rows, RP]: branch c of h times the folded down (and inject) weight."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < n_rows
    rows = rows.to(tl.int64)
    rr = tl.arange(0, R)
    ii = tl.arange(0, INJ_N)
    kb = tl.arange(0, BLOCK_K)
    acc = tl.zeros([BLOCK_M, R], tl.float32)
    inj = tl.zeros([BLOCK_M, INJ_N], tl.float32)
    for c in tl.static_range(HC):
        if HAS_SUMSQ:
            ss = tl.load(sumsq + rows * HC + c, mask=rmask, other=0.0)
        else:
            ss = tl.zeros([BLOCK_M], tl.float32)
            for k0 in range(0, HS, BLOCK_K):
                xx = tl.load(
                    x + rows[:, None] * s_x + c * HS + k0 + kb[None, :],
                    mask=rmask[:, None],
                    other=0.0,
                ).to(tl.float32)
                ss += tl.sum(xx * xx, axis=1)
        r = tl.rsqrt(ss / HS + eps)
        tl.store(rstd + rows * HC + c, r, mask=rmask)
        base = part + (c * n_rows + rows[:, None]) * RP
        p = tl.load(base + rr[None, :], mask=rmask[:, None], other=0.0)
        acc += p.to(tl.float32) * r[:, None]
        if HAS_INJ:
            q = tl.load(base + R + ii[None, :], mask=rmask[:, None], other=0.0)
            inj += q.to(tl.float32) * r[:, None]
    a = acc * inv_hc
    a = a * tl.sigmoid(a)
    tl.store(
        act + rows[:, None] * R + rr[None, :],
        a.to(act.dtype.element_ty),
        mask=rmask[:, None],
    )
    if HAS_INJ:
        tl.store(
            logits + rows[:, None] * HC + ii[None, :],
            inj,
            mask=rmask[:, None] & (ii[None, :] < HC),
        )


@triton.jit
def _hc_prefill_up_kernel(
    act,
    w_up,
    x,
    rstd,
    norm_w,
    out,
    n_rows,
    s_x,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(act[m] . w_up[c * HS + j]) * normed[m, c * HS + j]"""
    # Column blocks of one row block run next to each other and share its act rows in L2.
    n_j: tl.constexpr = HS // BLOCK_J
    pid = tl.program_id(0)
    rows = (pid // n_j) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid % n_j) * BLOCK_J + tl.arange(0, BLOCK_J)
    rmask = rows < n_rows
    rows = rows.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
    for c in tl.static_range(HC):
        lg = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
        for r0 in tl.static_range(0, R, BLOCK_R):
            rr = r0 + tl.arange(0, BLOCK_R)
            a = tl.load(
                act + rows[:, None] * R + rr[None, :], mask=rmask[:, None], other=0.0
            )
            b = tl.load(w_up + (c * HS + cols)[None, :] * R + rr[:, None])
            lg = tl.dot(a, b, lg)
        xx = tl.load(
            x + rows[:, None] * s_x + c * HS + cols[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        r = tl.load(rstd + rows * HC + c, mask=rmask, other=0.0)
        nw = tl.load(norm_w + c * HS + cols).to(tl.float32)
        xn = (xx * r[:, None] * (1.0 + nw[None, :])).to(x.dtype.element_ty)
        acc += tl.sigmoid(lg) * xn.to(tl.float32)
    tl.store(
        out + rows[:, None] * s_out + cols[None, :],
        (acc * inv_hc).to(out.dtype.element_ty),
        mask=rmask[:, None],
    )


@triton.jit
def _hc_prefill_combine_kernel(
    y,
    h,
    logits,
    out,
    sumsq,
    n_rows,
    s_y,
    s_h,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    HAS_SUMSQ: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # The HC branch programs of one row block run next to each other and share y in L2.
    pid = tl.program_id(0)
    c = pid % HC
    rows = (pid // HC) * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < n_rows
    rows = rows.to(tl.int64)
    offs = tl.arange(0, HS)
    g = 2.0 * tl.sigmoid(
        tl.load(logits + rows * HC + c, mask=rmask, other=0.0) * inv_hc
    )
    yy = tl.load(
        y + rows[:, None] * s_y + offs[None, :], mask=rmask[:, None], other=0.0
    ).to(tl.float32)
    hh = tl.load(
        h + rows[:, None] * s_h + c * HS + offs[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.float32)
    o = (hh + g[:, None] * yy).to(out.dtype.element_ty)
    tl.store(
        out + rows[:, None] * s_out + c * HS + offs[None, :], o, mask=rmask[:, None]
    )
    if HAS_SUMSQ:
        of = o.to(tl.float32)
        tl.store(sumsq + rows * HC + c, tl.sum(of * of, axis=1), mask=rmask)


def hc_prefill_supported(
    h: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> bool:
    lowrank = w_down.shape[0]
    return (
        h.ndim == 2
        and h.is_contiguous()
        and h.dtype in (torch.bfloat16, torch.float16)
        and h.shape[1] == hc * hs
        and w_down.dtype == w_up.dtype == h.dtype
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and w_down.shape == (lowrank, hc * hs)
        and w_up.shape == (hc * hs, lowrank)
        and hs % 128 == 0
        and hs & (hs - 1) == 0
        and lowrank in (128, 256)
    )


def fold_down_weight(
    norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_inj: Optional[torch.Tensor],
    hc: int,
    hs: int,
) -> torch.Tensor:
    """[HC, R (+ 16 with inject), HS]: ``[w_down; w_inj; 0] * (1 + norm_w)``, one branch per batch."""
    w = w_down
    if w_inj is not None:
        pad = w_inj.new_zeros((_INJ_N - w_inj.shape[0], w_inj.shape[1]))
        w = torch.cat([w_down, w_inj, pad])
    w = (w.float() * (1.0 + norm_w.float())).to(w_down.dtype)
    return w.view(-1, hc, hs).transpose(0, 1).contiguous()


def hc_prefill_mix(
    h: torch.Tensor,
    sumsq: Optional[torch.Tensor],
    norm_w: torch.Tensor,
    w_fold: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc: int,
    hs: int,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``GatedResidual.mix`` with ``hc_per_branch_norm`` for prefill-sized rows.

    ``w_fold`` comes from ``fold_down_weight``. Returns the mixed [rows, HS]
    input and, when ``w_fold`` has the inject rows, the FP32 [rows, HC] inject
    logits ``hc_norm(h) @ block_inject_weight.T``. ``sumsq`` is the [rows, HC]
    FP32 per-branch sum of squares of ``h`` from ``hc_prefill_combine``, or None
    to compute it here."""
    rows = h.shape[0]
    lowrank = w_up.shape[1]
    rp = w_fold.shape[1]
    has_inj = rp > lowrank
    part = torch.bmm(h.view(rows, hc, hs).transpose(0, 1), w_fold.transpose(1, 2))
    act = torch.empty((rows, lowrank), dtype=h.dtype, device=h.device)
    rstd = torch.empty((rows, hc), dtype=torch.float32, device=h.device)
    logits = (
        torch.empty((rows, hc), dtype=torch.float32, device=h.device)
        if has_inj
        else None
    )
    block_m = 16
    _hc_prefill_reduce_kernel[(triton.cdiv(rows, block_m),)](
        part,
        h,
        sumsq if sumsq is not None else rstd,
        act,
        logits if logits is not None else rstd,
        rstd,
        rows,
        h.stride(0),
        eps,
        1.0 / hc,
        HC=hc,
        HS=hs,
        R=lowrank,
        RP=rp,
        INJ_N=_INJ_N,
        HAS_SUMSQ=sumsq is not None,
        HAS_INJ=has_inj,
        BLOCK_M=block_m,
        BLOCK_K=128,
        num_warps=4,
    )
    out = torch.empty((rows, hs), dtype=h.dtype, device=h.device)
    block_m, block_j = 64, 64
    _hc_prefill_up_kernel[(triton.cdiv(rows, block_m) * (hs // block_j),)](
        act,
        w_up,
        h,
        rstd,
        norm_w,
        out,
        rows,
        h.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        R=lowrank,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=128 if lowrank % 128 == 0 else lowrank,
        num_warps=4,
        num_stages=1,
    )
    return out, logits


def hc_prefill_combine(
    y: torch.Tensor,
    h: torch.Tensor,
    logits: torch.Tensor,
    hc: int,
    hs: int,
    want_sumsq: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``GatedResidual.combine`` with the inject logits of ``hc_prefill_mix``.

    With ``want_sumsq``, also the [rows, HC] FP32 per-branch sum of squares of
    the BF16 result, for the next ``hc_prefill_mix``."""
    rows = h.shape[0]
    out = torch.empty_like(h)
    sumsq = (
        torch.empty((rows, hc), dtype=torch.float32, device=h.device)
        if want_sumsq
        else None
    )
    block_m = 4
    _hc_prefill_combine_kernel[(triton.cdiv(rows, block_m) * hc,)](
        y,
        h,
        logits,
        out,
        sumsq if sumsq is not None else logits,
        rows,
        y.stride(0),
        h.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        HAS_SUMSQ=want_sumsq,
        BLOCK_M=block_m,
        num_warps=8,
    )
    return out, sumsq
