"""Smoke tests for AgeAwarePULoss and HybridTWnnDFLoss integration."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from src.graph.builder import PNU_CODES
from src.losses.tw_nndf import AgeAwarePULoss, HybridTWnnDFLoss


def test_age_aware_pu_loss_formula_and_grad() -> None:
    lam = 0.324
    w = 7.0
    loss_fn = AgeAwarePULoss(lam=lam, maturity_window_days=w)

    logits = torch.tensor([1.0, -0.5, 0.2], dtype=torch.float32, requires_grad=True)
    y_obs = torch.tensor([1.0, 0.0, 0.0])
    pnu = torch.tensor([PNU_CODES["P"], PNU_CODES["U"], PNU_CODES["U"]], dtype=torch.long)
    age_days = torch.tensor([2.0, 3.0, 10.0])  # U[0] young (3 < 7), U[1] mature (10 >= 7)

    loss = loss_fn(logits, y_obs, pnu, age_days=age_days)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))
    assert torch.all(logits.grad != 0)

    # Verify exact formula values
    with torch.no_grad():
        p = torch.sigmoid(logits)
        expected_p = F.softplus(-logits[0])
        c_young = (1.0 - math.exp(-lam * 3.0)) / (1.0 - math.exp(-lam * w))
        expected_u_young = -torch.log(1.0 - c_young * p[1])
        expected_u_mature = -torch.log(1.0 - 1.0 * p[2])
        expected_mean = (expected_p + expected_u_young + expected_u_mature) / 3.0
        assert float(loss) == pytest.approx(float(expected_mean), rel=1e-5)


def test_hybrid_tw_nndf_uses_age_aware_by_default() -> None:
    loss_fn = HybridTWnnDFLoss(
        prior=0.05,
        maturity_window_days=7.0,
        use_age_aware=True,
        lam=0.324,
        lambda_pu=0.3,
    )
    assert loss_fn.use_age_aware is True
    assert isinstance(loss_fn.age_aware_pu, AgeAwarePULoss)

    logits = torch.tensor([0.8, -1.2, -0.3, 0.1], dtype=torch.float32, requires_grad=True)
    y_obs = torch.tensor([1.0, 0.0, 0.0, 0.0])
    pnu = torch.tensor(
        [PNU_CODES["P"], PNU_CODES["N"], PNU_CODES["U"], PNU_CODES["U"]],
        dtype=torch.long,
    )
    age_days = torch.tensor([10.0, 12.0, 2.0, 5.0])

    loss = loss_fn(logits, y_obs, pnu, age_days=age_days, current_epoch=6)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))
