"""External PU and delayed-feedback baselines (RQF-03).

Implemented baselines
---------------------
* ``nnPU`` (Kiryo et al., NeurIPS 2017): Non-negative PU risk with ``gamma=0.5, beta=0.0``.
* ``FNW``  (Ktena et al., RecSys 2019): Fake-Negative Weighted BCE with ``w = c(age)`` on zeros.
* ``FSIW`` (Yasui et al., WWW 2020): Feedback Shift Importance Weighting with ``w = 1 / P(s=1 | age)``.

All classes share the project loss signature ``loss(preds, y_obs, pnu_status, *, age_days=None, in_train_view=None)``
and never access ``y_true``.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.graph.builder import PNU_CODES
from src.losses import PNU_P, PNU_U, prepare_inputs, zero_loss
from src.losses.delay_ipw import LambdaEstMethod, estimate_lambda_from_mature_cohort


class nnPU(nn.Module):
    """Non-negative Positive-Unlabeled loss (Kiryo et al., 2017).

    Args:
        prior: positive class prior ``pi`` in (0, 1).
        gamma: gradient-ascent discount factor (default 0.5).
        beta: negative-risk tolerance (default 0.0).
        unlabeled_statuses: statuses forming U (default ``("N", "U")`` = all non-positive rows).
    """

    def __init__(
        self,
        prior: float = 0.05,
        gamma: float = 0.5,
        beta: float = 0.0,
        unlabeled_statuses: Sequence[str] = ("N", "U"),
    ) -> None:
        super().__init__()
        if not 0.0 < prior < 1.0:
            raise ValueError("prior must be in (0, 1).")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1].")
        if beta < 0.0:
            raise ValueError("beta must be >= 0.")
        statuses = tuple(unlabeled_statuses)
        if not statuses or any(s not in ("U", "N") for s in statuses):
            raise ValueError("unlabeled_statuses must be a non-empty subset of ('U', 'N').")

        self.prior = float(prior)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.unlabeled_statuses = statuses
        self.register_buffer(
            "_unlabeled_codes",
            torch.tensor([PNU_CODES[s] for s in statuses], dtype=torch.long),
            persistent=False,
        )
        self.last_risks: dict[str, Tensor] | None = None

    def forward(
        self,
        preds: Tensor,
        y_obs: Tensor,
        pnu_status: Tensor,
        *,
        age_days: Tensor | None = None,
        in_train_view: Tensor | None = None,
    ) -> Tensor:
        preds, _, pnu, view = prepare_inputs(preds, y_obs, pnu_status, in_train_view)
        pos = view & (pnu == PNU_P)
        unl = view & torch.isin(pnu, self._unlabeled_codes.to(pnu.device))
        if not bool(pos.any()) or not bool(unl.any()):
            self.last_risks = None
            return zero_loss(preds)

        pos_risk = self.prior * F.softplus(-preds[pos]).mean()
        neg_raw = F.softplus(preds[unl]).mean() - self.prior * F.softplus(preds[pos]).mean()
        use_ascent = neg_raw < -self.beta
        loss = torch.where(use_ascent, -self.gamma * neg_raw, pos_risk + neg_raw)
        self.last_risks = {
            "pos_risk": pos_risk.detach(),
            "neg_risk_raw": neg_raw.detach(),
            "neg_risk": torch.clamp(neg_raw, min=0.0).detach(),
            "clamped": (neg_raw < 0.0).to(preds.dtype).detach(),
            "ascent": use_ascent.to(preds.dtype).detach(),
        }
        return loss


class _DelayCDFBase(nn.Module):
    """Shared mature-cohort lambda estimator and ``c(age)`` helper for FNW and FSIW."""

    def __init__(
        self,
        lam: float | None = None,
        maturity_window_days: float = 7.0,
        estimate_lambda_from_mature: bool = True,
    ) -> None:
        super().__init__()
        if lam is not None and lam <= 0.0:
            raise ValueError("lam must be > 0.")
        if lam is None and not estimate_lambda_from_mature:
            raise ValueError("lam must be > 0 when estimate_lambda_from_mature=False.")
        if maturity_window_days <= 0.0:
            raise ValueError("maturity_window_days must be > 0.")
        self.lam: float | None = None if lam is None else float(lam)
        self.maturity_window_days = float(maturity_window_days)
        self.estimate_lambda_from_mature = bool(estimate_lambda_from_mature)

    def fit_lambda_from_mature(
        self,
        age_days: Tensor,
        y_obs: Tensor,
        *,
        delay_days: Tensor | None = None,
        detection_time: Tensor | None = None,
        time: Tensor | None = None,
        in_train_view: Tensor | None = None,
        method: LambdaEstMethod = "weibull_mle",
    ) -> float:
        """Estimate and cache ``self.lam`` solely from the mature cohort (age >= W)."""
        self.lam = estimate_lambda_from_mature_cohort(
            age_days,
            y_obs,
            self.maturity_window_days,
            delay_days=delay_days,
            detection_time=detection_time,
            time=time,
            in_train_view=in_train_view,
            method=method,
        )
        return self.lam

    def _effective_lam(self) -> float:
        if self.lam is not None:
            return self.lam
        return math.log(2.0) / max(self.maturity_window_days / 2.0, 1e-6)

    def _c_factor(self, age_days: Tensor, like: Tensor) -> Tensor:
        lam = self._effective_lam()
        age = age_days.reshape(-1).to(device=like.device, dtype=like.dtype).clamp(min=0.0)
        denom = max(1.0 - math.exp(-lam * self.maturity_window_days), 1e-12)
        c_young = (1.0 - torch.exp(-lam * age)) / denom
        return torch.where(
            age >= self.maturity_window_days,
            torch.ones_like(age),
            c_young,
        ).clamp(0.0, 1.0)


class FNW(_DelayCDFBase):
    """Fake-Negative Weighted loss (Ktena et al., 2019) with ``w = c(age)`` on observed zeros."""

    def __init__(
        self,
        lam: float | None = None,
        maturity_window_days: float = 7.0,
        min_weight: float = 0.0,
        estimate_lambda_from_mature: bool = True,
    ) -> None:
        super().__init__(
            lam=lam,
            maturity_window_days=maturity_window_days,
            estimate_lambda_from_mature=estimate_lambda_from_mature,
        )
        if not 0.0 <= min_weight <= 1.0:
            raise ValueError("min_weight must be in [0, 1].")
        self.min_weight = float(min_weight)

    def forward(
        self,
        preds: Tensor,
        y_obs: Tensor,
        pnu_status: Tensor,
        *,
        age_days: Tensor | None = None,
        in_train_view: Tensor | None = None,
        delay_days: Tensor | None = None,
        detection_time: Tensor | None = None,
        time: Tensor | None = None,
    ) -> Tensor:
        if age_days is None:
            raise ValueError("FNW requires `age_days`.")
        preds, y, pnu, view = prepare_inputs(preds, y_obs, pnu_status, in_train_view)
        if self.lam is None and self.estimate_lambda_from_mature and (
            delay_days is not None or (detection_time is not None and time is not None)
        ):
            self.fit_lambda_from_mature(
                age_days,
                y,
                delay_days=delay_days,
                detection_time=detection_time,
                time=time,
                in_train_view=view,
            )
        if not bool(view.any()):
            return zero_loss(preds)

        c = self._c_factor(age_days, preds).clamp(min=self.min_weight)
        w = torch.where(pnu == PNU_P, torch.ones_like(c), c) * view.to(preds.dtype)
        bce = F.binary_cross_entropy_with_logits(preds, y, reduction="none")
        return (w * bce).sum() / w.sum().clamp_min(1e-8)


class FSIW(_DelayCDFBase):
    """Feedback Shift Importance Weighting (Yasui et al., 2020) with ``w = 1 / P(s=1 | age)``.

    Applied on observed-feedback rows (``s=1``, i.e. ``pnu != PNU_U``), where
    ``P(s=1 | age) = c(age)`` (equals 1 for mature negatives ``N``, and ``c(age)`` for
    observed positives ``P``).
    """

    def __init__(
        self,
        lam: float | None = None,
        maturity_window_days: float = 7.0,
        min_prob: float = 0.05,
        max_weight: float = 10.0,
        estimate_lambda_from_mature: bool = True,
    ) -> None:
        super().__init__(
            lam=lam,
            maturity_window_days=maturity_window_days,
            estimate_lambda_from_mature=estimate_lambda_from_mature,
        )
        if not 0.0 < min_prob <= 1.0:
            raise ValueError("min_prob must be in (0, 1].")
        if max_weight < 1.0:
            raise ValueError("max_weight must be >= 1.0.")
        self.min_prob = float(min_prob)
        self.max_weight = float(max_weight)

    def forward(
        self,
        preds: Tensor,
        y_obs: Tensor,
        pnu_status: Tensor,
        *,
        age_days: Tensor | None = None,
        in_train_view: Tensor | None = None,
        delay_days: Tensor | None = None,
        detection_time: Tensor | None = None,
        time: Tensor | None = None,
    ) -> Tensor:
        if age_days is None:
            raise ValueError("FSIW requires `age_days`.")
        preds, y, pnu, view = prepare_inputs(preds, y_obs, pnu_status, in_train_view)
        if self.lam is None and self.estimate_lambda_from_mature and (
            delay_days is not None or (detection_time is not None and time is not None)
        ):
            self.fit_lambda_from_mature(
                age_days,
                y,
                delay_days=delay_days,
                detection_time=detection_time,
                time=time,
                in_train_view=view,
            )
        scope = view & (pnu != PNU_U)
        if not bool(scope.any()):
            return zero_loss(preds)

        p_s = self._c_factor(age_days, preds).clamp(min=self.min_prob)
        w = (1.0 / p_s).clamp(min=1.0, max=self.max_weight) * scope.to(preds.dtype)
        bce = F.binary_cross_entropy_with_logits(preds, y, reduction="none")
        return (w * bce).sum() / w.sum().clamp_min(1e-8)


__all__ = ["nnPU", "FNW", "FSIW"]
