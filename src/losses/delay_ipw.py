"""Delay-weighted BCE: observed zeros are weighted by how old they are."""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.data.ieee_loader import SECONDS_PER_DAY
from src.losses import PNU_P, PNU_U, prepare_inputs, zero_loss

LambdaEstMethod = Literal["weibull_mle", "kaplan_meier"]


def lam_from_median_delay(median_days: float) -> float:
    """Rate ``lambda`` (1/day) of an exponential delay with the given median: ``ln 2 / median``.

    Only an approximation for Weibull delays (KHÔNG CHẮC, CẦN VERIFY): choose ``lam`` by a sweep.
    """
    if median_days <= 0:
        raise ValueError("median_days must be > 0.")
    return math.log(2.0) / median_days


def _weibull_mle_median(delays: Tensor) -> float:
    """Fit 2-parameter Weibull (k, scale) via 1D profile MLE on positive delays and return median."""
    d = delays.detach().to(torch.float64)
    if d.numel() == 1 or float(d.max() - d.min()) <= 1e-8:
        return max(float(d.median().item()), 1e-6)
    log_d = torch.log(d)
    mean_log_d = float(log_d.mean().item())
    log_max = float(log_d.max().item())

    def profile_eq(k: float) -> float:
        w = torch.exp(k * (log_d - log_max))
        return (1.0 / k) + mean_log_d - float((w * log_d).sum().item() / w.sum().clamp_min(1e-30).item())

    lo, hi = 0.05, 50.0
    if profile_eq(lo) <= 0.0:
        k_hat = lo
    elif profile_eq(hi) >= 0.0:
        k_hat = hi
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if profile_eq(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        k_hat = 0.5 * (lo + hi)

    log_scale = log_max + math.log(float(torch.exp(k_hat * (log_d - log_max)).mean().item())) / k_hat
    scale_hat = math.exp(log_scale)
    return max(scale_hat * (math.log(2.0) ** (1.0 / k_hat)), 1e-6)


def estimate_lambda_from_mature_cohort(
    age_days: Tensor,
    y_obs: Tensor,
    maturity_window_days: float,
    *,
    delay_days: Tensor | None = None,
    detection_time: Tensor | None = None,
    time: Tensor | None = None,
    in_train_view: Tensor | None = None,
    method: LambdaEstMethod = "weibull_mle",
) -> float:
    """Estimate exponential delay rate ``lambda = ln(2) / median_delay`` ONLY from the mature cohort (age >= W).

    Uses observed positives (``y_obs == 1``) within ``in_train_view & (age_days >= W)`` so immature rows
    and simulator config parameters (``lam_by_delay``) are never consulted. Never reads ``y_true``.
    """
    if maturity_window_days <= 0:
        raise ValueError("maturity_window_days must be > 0.")
    if method not in ("weibull_mle", "kaplan_meier"):
        raise ValueError("method must be 'weibull_mle' or 'kaplan_meier'.")

    age = age_days.reshape(-1).to(torch.float64)
    y = y_obs.reshape(-1).to(torch.float64)
    view = (
        torch.ones_like(age, dtype=torch.bool)
        if in_train_view is None
        else in_train_view.reshape(-1).bool()
    )
    mature_pos = view & (age >= float(maturity_window_days)) & (y > 0.5)

    if delay_days is not None:
        d_all = delay_days.reshape(-1).to(torch.float64)
    elif detection_time is not None and time is not None:
        d_all = (detection_time.reshape(-1).to(torch.float64) - time.reshape(-1).to(torch.float64)) / float(SECONDS_PER_DAY)
    else:
        return lam_from_median_delay(float(maturity_window_days) / 2.0)

    d = d_all[mature_pos]
    d = d[torch.isfinite(d) & (d > 0.0)]
    if d.numel() == 0:
        return lam_from_median_delay(float(maturity_window_days) / 2.0)

    if method == "kaplan_meier":
        median_days = max(float(d.median().item()), 1e-6)
    else:
        median_days = _weibull_mle_median(d)

    lam = math.log(2.0) / median_days
    return float(min(max(lam, 1e-5), 100.0))


class DelayIPWLoss(nn.Module):
    """Weighted BCE with ``w = 1 - exp(-lam * age_days)`` on observed zeros; P rows weigh 1.

    ``w(age)`` is the probability that a fraud of that age has already been reported when the delay is
    exponential with rate ``lam``: a fresh zero (age ~ 0) is almost surely "not reported yet" and barely
    counts; an old zero counts fully. KHÔNG CHẮC, CẦN VERIFY: this is the heuristic of the brief, NOT a
    proven unbiased estimator.

    Ambiguity in the brief ("BCE on P/N, weight N by age"), resolved by ``negative_scope``:
      * ``"all_zeros"`` (default): every observed zero (N and U) is weighted by age. Rows in N are all
        older than the maturity window, so their weight is ~1 and the age effect lives in U.
      * ``"mature_only"``: literal reading, U is masked and only N is weighted. Then the loss is
        nearly identical to ``MaturityMaskLoss`` (N weights are close to 1). Kept as an ablation.

    Args:
        lam: rate in 1/day (see ``lam_from_median_delay``); if ``None``, estimated from mature cohort.
        normalize: ``"weights"`` divides by the sum of weights (scale comparable to BCE);
            ``"count"`` divides by the number of rows in scope.
        min_weight: floor of the zero-row weights (0 -> a row at age 0 has no gradient).
        negative_scope: ``"all_zeros"`` or ``"mature_only"``.
        estimate_lambda_from_mature: when True and ``lam`` is None, estimate ``lam`` via
            ``estimate_lambda_from_mature_cohort``.
        maturity_window_days: maturity threshold W used when estimating ``lam`` from mature cohort.
    """

    def __init__(
        self,
        lam: float | None = None,
        normalize: str = "weights",
        min_weight: float = 0.0,
        negative_scope: str = "all_zeros",
        estimate_lambda_from_mature: bool = False,
        maturity_window_days: float | None = None,
    ) -> None:
        super().__init__()
        if lam is not None and lam <= 0:
            raise ValueError("lam must be > 0.")
        if lam is None and not estimate_lambda_from_mature:
            raise ValueError("lam must be provided when estimate_lambda_from_mature=False.")
        if maturity_window_days is not None and maturity_window_days <= 0:
            raise ValueError("maturity_window_days must be > 0.")
        if normalize not in ("weights", "count"):
            raise ValueError("normalize must be 'weights' or 'count'.")
        if not 0.0 <= min_weight <= 1.0:
            raise ValueError("min_weight must be in [0, 1].")
        if negative_scope not in ("all_zeros", "mature_only"):
            raise ValueError("negative_scope must be 'all_zeros' or 'mature_only'.")
        self.lam: float | None = None if lam is None else float(lam)
        self.normalize = normalize
        self.min_weight = float(min_weight)
        self.negative_scope = negative_scope
        self.estimate_lambda_from_mature = bool(estimate_lambda_from_mature)
        self.maturity_window_days = None if maturity_window_days is None else float(maturity_window_days)

    def fit_lambda_from_mature(
        self,
        age_days: Tensor,
        y_obs: Tensor,
        *,
        maturity_window_days: float | None = None,
        delay_days: Tensor | None = None,
        detection_time: Tensor | None = None,
        time: Tensor | None = None,
        in_train_view: Tensor | None = None,
        method: LambdaEstMethod = "weibull_mle",
    ) -> float:
        """Fit and store ``self.lam`` from mature cohort rows (age >= W)."""
        w_days = self.maturity_window_days if maturity_window_days is None else float(maturity_window_days)
        if w_days is None or w_days <= 0:
            raise ValueError("maturity_window_days > 0 is required to estimate lambda from mature cohort.")
        self.lam = estimate_lambda_from_mature_cohort(
            age_days,
            y_obs,
            w_days,
            delay_days=delay_days,
            detection_time=detection_time,
            time=time,
            in_train_view=in_train_view,
            method=method,
        )
        return self.lam

    def weights(self, pnu: Tensor, age_days: Tensor) -> Tensor:
        """Per-row weight before masking by ``in_train_view``."""
        if self.lam is None:
            raise RuntimeError("DelayIPWLoss.lam is not set yet; call fit_lambda_from_mature() or pass lam.")
        age = age_days.clamp(min=0.0)
        w_zero = (1.0 - torch.exp(-self.lam * age)).clamp(min=self.min_weight)
        w = torch.where(pnu == PNU_P, torch.ones_like(w_zero), w_zero)
        if self.negative_scope == "mature_only":
            w = torch.where(pnu == PNU_U, torch.zeros_like(w), w)
        return w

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
            raise ValueError("DelayIPWLoss needs age_days (see compute_age_days).")
        preds, y, pnu, view = prepare_inputs(preds, y_obs, pnu_status, in_train_view)
        age = age_days.reshape(-1).to(preds.dtype)
        if age.numel() != preds.numel():
            raise ValueError("age_days must have the same length as preds.")
        if self.lam is None and self.estimate_lambda_from_mature:
            self.fit_lambda_from_mature(
                age,
                y,
                delay_days=delay_days,
                detection_time=detection_time,
                time=time,
                in_train_view=view,
            )
        scope = view & (pnu != PNU_U) if self.negative_scope == "mature_only" else view
        if not bool(scope.any()):
            return zero_loss(preds)

        w = self.weights(pnu, age) * scope.to(preds.dtype)  # rows out of scope weigh 0
        bce = F.binary_cross_entropy_with_logits(preds, y, reduction="none")
        denom = w.sum() if self.normalize == "weights" else scope.sum().to(preds.dtype)
        return (w * bce).sum() / denom.clamp_min(1e-8)


def delay_ipw_loss(
    preds: Tensor,
    y_obs: Tensor,
    pnu_status: Tensor,
    *,
    age_days: Tensor,
    lam: float,
    in_train_view: Tensor | None = None,
    **kwargs,
) -> Tensor:
    """Functional form of :class:`DelayIPWLoss` (extra kwargs go to the constructor)."""
    return DelayIPWLoss(lam, **kwargs)(
        preds, y_obs, pnu_status, age_days=age_days, in_train_view=in_train_view
    )


__all__ = [
    "LambdaEstMethod",
    "lam_from_median_delay",
    "estimate_lambda_from_mature_cohort",
    "DelayIPWLoss",
    "delay_ipw_loss",
]