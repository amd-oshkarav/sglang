import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_prefill import (
    fold_down_weight,
    hc_prefill_combine,
    hc_prefill_mix,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-6


def _norm(h, norm_w, hc, hs):
    """GroupedGemmaRMSNorm(group_size=hs), rounded to the input dtype."""
    x = h.float().unflatten(-1, (hc, hs))
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return (x.flatten(-2) * (1.0 + norm_w.float())).to(h.dtype)


def _reference(h, y, norm_w, w_down, w_up, w_inj, hc, hs):
    """GatedResidual._mix_compute and _combine_compute in FP32 on the BF16 normed input."""
    normed = _norm(h, norm_w, hc, hs).float()
    act = F.silu(F.linear(normed, w_down.float()) / hc)
    gate = torch.sigmoid(F.linear(act, w_up.float())).unflatten(-1, (hc, hs))
    mixed = (gate * normed.unflatten(-1, (hc, hs))).mean(-2)
    logits = F.linear(normed, w_inj.float())
    inj = 2 * torch.sigmoid(logits / hc)
    combined = h.float().unflatten(-1, (hc, hs)) + inj[..., None] * y.float()[:, None]
    return mixed, logits, combined.flatten(-2)


def _inputs(rows, hc, hs, lowrank, dt):
    torch.manual_seed(0)
    h = (
        torch.randn(rows, hc * hs) * torch.linspace(0.5, 4.0, hc).repeat_interleave(hs)
    ).to(dt)
    y = torch.randn(rows, hs).to(dt)
    norm_w = (torch.randn(hc * hs) * 0.1).to(dt)
    w_down = (torch.randn(lowrank, hc * hs) / (hc * hs) ** 0.5).to(dt)
    w_up = (torch.randn(hc * hs, lowrank) / lowrank**0.5).to(dt)
    w_inj = (torch.randn(hc, hc * hs) / (hc * hs) ** 0.5).to(dt)
    return [t.to(DEVICE) for t in (h, y, norm_w, w_down, w_up, w_inj)]


def _close(a, b, atol, rtol=2e-2):
    torch.testing.assert_close(a.float(), b.float(), atol=atol, rtol=rtol)


# Large rows only on the GPU: the Triton interpreter takes minutes there. The
# interpreter's BF16 tl.dot is wrong (Triton 3.5), so the CPU run checks FP16 only.
_ROWS = [1, 37, 2048, 16384] if DEVICE == "cuda" else [1, 37, 130]
_DTYPES = [torch.bfloat16, torch.float16] if DEVICE == "cuda" else [torch.float16]


@pytest.mark.parametrize("rows", _ROWS)
@pytest.mark.parametrize("hs,lowrank", [(2048, 256), (128, 128)])
@pytest.mark.parametrize("with_sumsq", [False, True])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_hc_prefill_site(rows, hs, lowrank, with_sumsq, dtype):
    hc = 4
    h, y, norm_w, w_down, w_up, w_inj = _inputs(rows, hc, hs, lowrank, dtype)
    ref_mixed, ref_logits, ref_combined = _reference(
        h, y, norm_w, w_down, w_up, w_inj, hc, hs
    )
    sumsq = h.float().unflatten(-1, (hc, hs)).pow(2).sum(-1) if with_sumsq else None
    w_fold = fold_down_weight(norm_w, w_down, w_inj, hc, hs)
    mixed, logits = hc_prefill_mix(h, sumsq, norm_w, w_fold, w_up, EPS, hc, hs)
    _close(mixed, ref_mixed, atol=2e-2)
    _close(logits, ref_logits, atol=2e-2)
    combined, out_sumsq = hc_prefill_combine(y, h, ref_logits, hc, hs, want_sumsq=True)
    _close(combined, ref_combined, atol=3e-2)
    _close(
        out_sumsq,
        combined.float().unflatten(-1, (hc, hs)).pow(2).sum(-1),
        atol=1e-2,
        rtol=1e-4,
    )
    # The combine's sums of squares feed the next site's mix as well as its own norm pass.
    w_fold = fold_down_weight(norm_w, w_down, None, hc, hs)
    nxt, _ = hc_prefill_mix(combined, out_sumsq, norm_w, w_fold, w_up, EPS, hc, hs)
    nxt_ref, _ = hc_prefill_mix(combined, None, norm_w, w_fold, w_up, EPS, hc, hs)
    _close(nxt, nxt_ref, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
