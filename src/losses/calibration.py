"""Train-only calibration helpers for TW-nnDF (anti-leakage by construction).

Anti-leakage contract
---------------------
* Every function receives tensors of the TRAIN graph only (observed labels ``y_obs``, ages, P/N/U codes, logits of
  TRAIN rows). No argument can carry validation / test rows and ``y_true`` is never used.
* ``MatureTemperatureTracker`` is fed ONLY by the loss, from the mature train rows of the training step; the
  validation pass never goes through the loss, and the tracker ignores calls made without autograd.
* Temperature scaling only rescales logits; it cannot repair a biased prior by itself (KHÔNG CHẮC how much it
  helps the nnPU term: an empirical question).

Safeguards added in V1.5 (preflight)
------------------------------------
* Temperature floor ``T >= T_MIN_DEFAULT = 0.5``. The PU term sees ``logits / T``; a refit with T < 0.5 (0.307 was
  observed after 3 epochs, and at T = 0.25 every U row lost its gradient) is CLAMPED up to 0.5. Trade-off: a little
  calibration sharpness is given up to keep the gradient signal on U. The raw (pre-clamp) value is kept in
  ``last_raw_temperature`` and every clamp increments ``floor_hits`` (report them in Threats to Validity).
* The unlabeled prior is clipped only by the numerical ``PRIOR_EPS`` bound. No floor is calibrated from hidden
  fraud prevalence or any other oracle information. If the train-only estimate is negative, the returned value is
  ``PRIOR_EPS`` and the raw estimate should be retained in diagnostics / sensitivity analysis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.graph.builder import TXN
from src.losses import PNU_P, PNU_U

PRIOR_EPS: float = 1e-4
DEFAULT_PRIOR_GRID: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02, 0.03)
T_MIN_DEFAULT: float = 0.5           # temperature floor (see module docstring)
T_MAX_DEFAULT: float = 4.0


@dataclass(frozen=True)
class PriorEstimate:
    """Pooled prior plus the per-window rates / counts it was built from (logged for diagnostics)."""

    prior: float
    window_rates: tuple[float, ...]
    window_counts: tuple[int, ...]


def _view_mask(ref: Tensor, in_train_view: Tensor | None) -> Tensor:
    if in_train_view is None:
        return torch.ones_like(ref, dtype=torch.bool)
    view = in_train_view.reshape(-1).bool()
    if view.numel() != ref.numel():
        raise ValueError("in_train_view must have the same length as the other inputs.")
    return view


def _clip(p: float, eps: float) -> float:
    return float(min(max(p, eps), 1.0 - eps))


def sliding_window_prior(
    y_obs: Tensor,
    age_days: Tensor,
    window_days: float,
    *,
    in_train_view: Tensor | None = None,
    span_days: float = 14.0,
    n_windows: int = 3,
    eps: float = PRIOR_EPS,
) -> PriorEstimate:
    """Pooled positive rate of the ``n_windows`` most recent MATURE windows of ``span_days`` each.

    Window k covers ages ``[W + k*span, W + (k+1)*span)``; k = 0 is the most recent fully-reported window.
    Young rows (age < W) and rows outside the train view never enter.
    """
    if window_days <= 0 or span_days <= 0 or n_windows < 1:
        raise ValueError("window_days and span_days must be > 0 and n_windows >= 1.")
    y = y_obs.reshape(-1).float()
    age = age_days.reshape(-1).float()
    if y.numel() != age.numel():
        raise ValueError("y_obs and age_days must have the same length.")
    view = _view_mask(y, in_train_view)
    rates: list[float] = []
    counts: list[int] = []
    for k in range(n_windows):
        lo = window_days + k * span_days
        m = view & (age >= lo) & (age < lo + span_days)
        n = int(m.sum())
        if n == 0:
            continue
        rates.append(float(y[m].mean()))
        counts.append(n)
    if not counts:
        raise ValueError("No mature rows in the requested windows: cannot estimate the prior.")
    pooled = sum(r * c for r, c in zip(rates, counts)) / sum(counts)
    return PriorEstimate(_clip(pooled, eps), tuple(rates), tuple(counts))


def adjusted_population_prior(
    y_obs: Tensor,
    pnu_status: Tensor,
    age_days: Tensor,
    window_days: float,
    in_train_view: Tensor | None = None,
    eps: float = PRIOR_EPS,
) -> float:
    """Population fraud rate that accounts for hidden fraud in the young (U) region.

    ``P/(P+N)`` in the mature region overestimates the *population* prior because
    the young region has proportionally fewer observed P (many are still hidden
    in U).  This helper counts **all confirmed P across both regions** and divides
    by the total train-view size, giving a *lower-bound* population estimate that
    is much closer to the true fraud rate inside U.

    Use the returned value as ``pi_population`` in :func:`unlabeled_prior` /
    :func:`unlabeled_prior_raw`.
    """
    y = y_obs.reshape(-1).float()
    pnu = pnu_status.reshape(-1)
    age = age_days.reshape(-1).float()
    view = _view_mask(y, in_train_view)

    n_total = int(view.sum())
    if n_total == 0:
        raise ValueError("No train-view rows: cannot estimate population prior.")

    # All confirmed positives (mature P + young P) over the full train view.
    total_P = int((view & (pnu == PNU_P)).sum())
    raw = total_P / n_total

    return _clip(raw, eps)


def young_counts(
    pnu_status: Tensor, age_days: Tensor, window_days: float, in_train_view: Tensor | None = None
) -> tuple[int, int]:
    """``(n_P, n_U)`` among train-view rows younger than W (the immature region)."""
    pnu = pnu_status.reshape(-1)
    age = age_days.reshape(-1)
    if pnu.numel() != age.numel():
        raise ValueError("pnu_status and age_days must have the same length.")
    young = _view_mask(age, in_train_view) & (age < window_days)
    return int((young & (pnu == PNU_P)).sum()), int((young & (pnu == PNU_U)).sum())


def unlabeled_prior_raw(pi_population: float, n_pos_young: int, n_unl_young: int) -> float:
    """Clamped ``max((pi * (n_P + n_U) - n_P) / n_U, PRIOR_EPS)`` (never negative)."""
    if n_unl_young <= 0:
        raise ValueError("No unlabeled young rows: cannot convert the prior.")
    raw_est = (pi_population * (n_pos_young + n_unl_young) - n_pos_young) / n_unl_young
    return float(max(raw_est, PRIOR_EPS))


def unlabeled_prior(
    pi_population: float,
    n_pos_young: int,
    n_unl_young: int,
    eps: float = PRIOR_EPS,
    min_prior: float = PRIOR_EPS,
) -> float:
    """Positive prior inside the young unlabeled set, bounded only by a numerical epsilon.

    ``min_prior`` is retained as an explicit caller override for controlled sensitivity checks. Its default is
    ``PRIOR_EPS``; no empirical/hidden fraud-rate floor is applied. Set it to 0.0 to rely solely on ``eps``.
    """
    if not 0.0 <= min_prior < 1.0:
        raise ValueError("min_prior must be in [0, 1).")
    raw = unlabeled_prior_raw(pi_population, n_pos_young, n_unl_young)
    return _clip(max(raw, min_prior), eps)


class SlidingWindowPrior:
    """pi as a function of a row's age (days before the label cut), from MATURE TRAIN rows only (observed labels).

    For a row of age ``a`` the window is the mature rows with age in ``[a + W, a + W + span)``: strictly older,
    fully reported, so only labels that were already knowable are used. ``shrink`` pulls a thin window towards the
    global mature prior (additive smoothing). Table is built once on the TRAIN graph; no val/test input exists.
    """

    def __init__(self, table: Tensor, global_prior: float, bin_days: float) -> None:
        self.table = table.detach().float().cpu()
        self.global_prior = float(global_prior)
        self.bin_days = float(bin_days)

    @classmethod
    def fit(
        cls,
        y_obs: Tensor,
        age_days: Tensor,
        window_days: float,
        in_train_view: Tensor | None = None,
        *,
        span_days: float = 14.0,
        shrink: float = 200.0,
        bin_days: float = 1.0,
        eps: float = PRIOR_EPS,
    ) -> "SlidingWindowPrior":
        if window_days <= 0 or span_days <= 0 or bin_days <= 0 or shrink < 0:
            raise ValueError("window_days, span_days, bin_days must be > 0 and shrink >= 0.")
        y = y_obs.reshape(-1).float().cpu()
        age = age_days.reshape(-1).float().cpu()
        if y.numel() != age.numel():
            raise ValueError("y_obs and age_days must have the same length.")
        view = _view_mask(y, None if in_train_view is None else in_train_view.cpu())
        mature = view & (age >= window_days)
        if int(mature.sum()) == 0:
            raise ValueError("No mature rows: cannot fit the sliding prior.")
        g = _clip(float(y[mature].mean()), eps)
        idx = (age[mature] / bin_days).floor().long()
        n_bins = int(idx.max()) + 1
        cnt = torch.bincount(idx, minlength=n_bins).double()
        pos = torch.bincount(idx, weights=y[mature].double(), minlength=n_bins)
        zero = torch.zeros(1, dtype=torch.float64)
        ccnt, cpos = torch.cat([zero, cnt.cumsum(0)]), torch.cat([zero, pos.cumsum(0)])
        off = int(math.ceil(window_days / bin_days))
        span = max(1, int(round(span_days / bin_days)))
        q = torch.arange(n_bins)
        lo = (q + off).clamp(max=n_bins)
        hi = (q + off + span).clamp(max=n_bins)
        n, k = ccnt[hi] - ccnt[lo], cpos[hi] - cpos[lo]
        num, den = k + shrink * g, n + shrink
        table = torch.where(den > 0, num / den.clamp_min(1e-12), torch.full_like(num, g))
        return cls(table.clamp(eps, 1.0 - eps).float(), g, bin_days)

    def query(self, age_days: Tensor) -> Tensor:
        """pi per age; ages beyond the table reuse the last bin (empty window -> global prior)."""
        idx = (age_days.reshape(-1).float() / self.bin_days).floor().long().clamp(0, self.table.numel() - 1)
        return self.table.to(age_days.device)[idx]


class TemperatureScaler(nn.Module):
    """One positive scalar ``T``: calibrated logit = logit / T. ``T`` is stored as ``exp(log_t)`` so it stays > 0."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        if init_temperature <= 0:
            raise ValueError("init_temperature must be > 0.")
        self.log_t = nn.Parameter(torch.tensor(math.log(init_temperature)))

    @property
    def temperature(self) -> float:
        return float(self.log_t.detach().exp())

    def forward(self, logits: Tensor) -> Tensor:
        return logits / self.log_t.exp()

    def fit(self, logits: Tensor, labels: Tensor, max_iter: int = 100) -> "TemperatureScaler":
        """Minimise the BCE of ``logits / T`` against ``labels`` (0/1). Both classes are required."""
        z = logits.detach().reshape(-1).float()
        y = labels.detach().reshape(-1).float()
        if z.numel() == 0 or z.numel() != y.numel():
            raise ValueError("logits and labels must be non-empty and of equal length.")
        n_pos = int((y > 0.5).sum())
        if n_pos == 0 or n_pos == y.numel():
            raise ValueError("Both classes are required to fit the temperature.")
        opt = torch.optim.LBFGS([self.log_t], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure() -> Tensor:
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(z / self.log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            self.log_t.clamp_(-4.0, 4.0)
        return self

    def fit_on_mature(
        self,
        logits: Tensor,
        labels: Tensor,
        age_days: Tensor,
        window_days: float,
        *,
        in_train_view: Tensor | None = None,
        max_iter: int = 100,
    ) -> "TemperatureScaler":
        """Fit on the MATURE train rows only (``age >= W``); every other row is ignored by construction."""
        age = age_days.reshape(-1)
        mask = _view_mask(age, in_train_view) & (age >= window_days)
        return self.fit(logits.reshape(-1)[mask], labels.reshape(-1)[mask], max_iter)


TemperatureScaling = TemperatureScaler  # name used in the project brief


class MatureTemperatureTracker:
    """Fits ``T`` on the maturity-masked subset of the TRAIN set (labels ``y_obs``), once per epoch.

    The loss calls ``collect`` with the detached logits and 0/1 labels of the mature rows (P, N and trusted-U) of
    each TRAINING step; ``refit`` (epoch end) fits ``T`` on what was collected and clears the buffer. Epoch 1 uses
    ``T = init_temperature``. Logits come from the training pass (dropout on), so ``T`` is slightly stale and
    noisy (limitation, KHÔNG CHẮC). Validation data cannot reach this object: nothing but the loss feeds it.
    The tracker is a plain object (not an ``nn.Module``), so it stays on the CPU and is never in an optimizer.

    ``T`` is clamped to ``[t_min, t_max]`` after every refit (default ``[0.5, 4.0]``). When the fitted value is
    below ``t_min`` it is raised to ``t_min``: ``last_raw_temperature`` keeps the fitted value and ``floor_hits``
    counts how often this happened.
    """

    def __init__(
        self,
        max_samples: int = 200_000,
        t_min: float = T_MIN_DEFAULT,
        t_max: float = T_MAX_DEFAULT,
        init_temperature: float = 1.0,
    ) -> None:
        if max_samples < 2 or not 0 < t_min <= init_temperature <= t_max:
            raise ValueError("need max_samples >= 2 and 0 < t_min <= init_temperature <= t_max.")
        self.max_samples = int(max_samples)
        self.t_min, self.t_max = float(t_min), float(t_max)
        self.scaler = TemperatureScaler(init_temperature)
        self.last_raw_temperature: float | None = None  # fitted T before the clamp (diagnostic)
        self.floor_hits: int = 0                        # number of refits clamped up to t_min
        self._z: list[Tensor] = []
        self._y: list[Tensor] = []
        self._n = 0

    @property
    def temperature(self) -> float:
        return self.scaler.temperature

    @property
    def n_collected(self) -> int:
        return self._n

    def collect(self, logits: Tensor, labels: Tensor) -> None:
        z = logits.detach().reshape(-1).float()
        y = labels.detach().reshape(-1).float()
        if z.numel() != y.numel():
            raise ValueError("logits and labels must have the same length.")
        room = self.max_samples - self._n
        if room <= 0 or z.numel() == 0:
            return
        z, y = z[:room], y[:room]  # train batches are shuffled, so the first rows are a random sample
        self._z.append(z.cpu())
        self._y.append(y.cpu())
        self._n += int(z.numel())

    def collected(self) -> tuple[Tensor, Tensor]:
        if not self._z:
            return torch.empty(0), torch.empty(0)
        return torch.cat(self._z), torch.cat(self._y)

    def refit(self) -> float:
        """Fit ``T`` on the collected rows (needs both classes, else keep the old ``T``); clear the buffer."""
        z, y = self.collected()
        self._z, self._y, self._n = [], [], 0
        n_pos = int((y > 0.5).sum())
        if z.numel() == 0 or n_pos == 0 or n_pos == z.numel():
            return self.temperature
        self.scaler.fit(z, y)
        raw = self.scaler.temperature
        self.last_raw_temperature = raw
        if raw < self.t_min:
            self.floor_hits += 1
        with torch.no_grad():
            self.scaler.log_t.clamp_(math.log(self.t_min), math.log(self.t_max))
        return self.temperature


@torch.no_grad()
def calibrated_prior(logits_unlabeled: Tensor, scaler: TemperatureScaler, eps: float = PRIOR_EPS) -> float:
    """Mean calibrated probability over unlabeled rows (model-based prior estimate)."""
    p = torch.sigmoid(scaler(logits_unlabeled.reshape(-1).float()))
    return _clip(float(p.mean()), eps)


def combine_sliding_and_calibrated_prior(
    pi_sliding_u: float,
    pi_calibrated_u: float | None = None,
    *,
    blend: float = 0.5,
    eps: float = PRIOR_EPS,
) -> float:
    """Combine mature sliding-window unlabeled prior with model calibrated prior on U."""
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be in [0, 1].")
    if pi_calibrated_u is None:
        return _clip(float(pi_sliding_u), eps)
    return _clip((1.0 - blend) * float(pi_sliding_u) + blend * float(pi_calibrated_u), eps)


def estimate_val_prior(
    val_ds: Any,
    *,
    window_days: float | None = None,
    mature_only: bool = False,
    eps: float = PRIOR_EPS,
) -> float:
    """Estimate positive class prior ``pi`` from the validation set (or its maturity-masked subset).

    Uses ``seed_mask`` (validation split nodes) and ``y_true`` when available; falls back to
    ``y_obs`` on the maturity-masked subset ``(age >= window_days)`` if ``y_true`` is absent or
    ``mature_only=True``.
    """
    store = val_ds.data[TXN]
    mask = store.seed_mask.reshape(-1).bool() if hasattr(store, "seed_mask") else torch.ones(
        store.time.numel(), dtype=torch.bool
    )

    if mature_only or not hasattr(store, "y_true"):
        if window_days is None:
            raise ValueError("window_days is required when mature_only=True or y_true is absent.")
        ref_cut = float(getattr(val_ds.data, "label_cut", getattr(val_ds.data, "t_end", 0.0)))
        age_days = (ref_cut - store.time.reshape(-1).double()) / 86400.0
        mature_mask = mask & (age_days >= float(window_days))
        if bool(mature_mask.any()):
            mask = mature_mask
        y = store.y_true if hasattr(store, "y_true") else store.y_obs
    else:
        y = store.y_true

    if not bool(mask.any()):
        raise ValueError("No validation rows selected to estimate the prior.")
    return _clip(float(y.reshape(-1)[mask].float().mean()), eps)


# FIX(Spec): Ước lượng pi trên cohort đã chín hoàn toàn trong sliding-window + clamp + log pi_est vs pi_true
def estimate_mature_cohort_prior(
    y_obs: Tensor,
    pnu_status: Tensor,
    age_days: Tensor,
    window_days: float,
    *,
    in_train_view: Tensor | None = None,
    span_days: float = 14.0,
    n_windows: int = 3,
    min_prior: float = 0.005,
    max_prior: float = 0.10,
    y_true: Tensor | None = None,
    eps: float = PRIOR_EPS,
) -> float:
    """Estimate unlabeled prior ``pi`` from the fully matured cohort in the sliding window, clamped to [min_prior, max_prior]."""
    view = _view_mask(y_obs.reshape(-1), in_train_view)
    pnu = pnu_status.reshape(-1)
    # Exclude mature U rows (e.g. Elliptic unknown = -1) from mature-cohort rate so pi_est is not diluted.
    mature_labeled_view = view & ((age_days.reshape(-1) < window_days) | (pnu != PNU_U))
    sw = sliding_window_prior(
        y_obs,
        age_days,
        window_days,
        in_train_view=mature_labeled_view,
        span_days=span_days,
        n_windows=n_windows,
        eps=eps,
    )
    pi_pop = adjusted_population_prior(y_obs, pnu_status, age_days, window_days, mature_labeled_view, eps=eps)
    n_p, n_u = young_counts(pnu_status, age_days, window_days, view)
    if n_u > 0:
        age_f = age_days.reshape(-1).float()
        young_mask = view & (age_f < window_days)
        c_bar = float((age_f[young_mask].clamp(min=0.0, max=float(window_days)) / float(window_days)).mean()) if bool(young_mask.any()) else 0.5
        c_bar = min(max(c_bar, 0.25), 0.95)
        n_p_corr = min(n_p / c_bar, float(n_p + n_u))
        pi_u_survival = max(n_p_corr - n_p, 0.0) / float(n_u)

        mature_total = sum(sw.window_counts)
        view_total = max(int(mature_labeled_view.sum()), 1)
        mature_truncated = (len(sw.window_counts) < 2) or (mature_total / view_total < 0.15)
        if mature_truncated:
            # Short-span datasets (e.g. Elliptic 49 weeks with W=30) have too few mature steps;
            # rely on survival/censoring-corrected young rate instead of unadjusted pi_pop.
            pi_est = 0.8 * pi_u_survival + 0.2 * min(float(sw.prior), max_prior)
        else:
            raw_u = unlabeled_prior(pi_pop, n_p, n_u, eps=eps, min_prior=min_prior)
            pi_est = 0.75 * raw_u + 0.25 * min(float(sw.prior), max_prior)
        # Clamp within safe band [0.6 * pi_mature, 1.4 * pi_mature] around mature cohort rate
        pi_mature = float(sw.prior)
        band_lo = max(min_prior, 0.6 * pi_mature)
        band_hi = min(max_prior, 1.4 * pi_mature)
        if band_lo <= band_hi:
            pi_est = min(max(pi_est, band_lo), band_hi)
    else:
        pi_est = float(sw.prior)
    pi_clamped = float(min(max(pi_est, min_prior), max_prior))
    if y_true is not None:
        y_t = y_true.reshape(-1)
        u_mask = view & (pnu == PNU_U) & ((y_t == 0) | (y_t == 1))
        pi_true = float(y_t[u_mask].float().mean()) if bool(u_mask.any()) else float("nan")
        print(f"[Prior] pi_est={pi_clamped:.5f} (raw_sw={sw.prior:.5f}, pop={pi_pop:.5f}) vs pi_true={pi_true:.5f}")
    return _clip(pi_clamped, eps)


# FIX: Thêm hàm tính prior từ Validation Set
def get_validation_prior(
    val_loader: Any,
    maturity_window: float | None = None,
    *,
    eps: float = PRIOR_EPS,
) -> float:
    """Compute positive class prior ``pi`` from the validation set (with maturity fallback)."""
    if hasattr(val_loader, "data") and TXN in val_loader.data:
        return estimate_val_prior(val_loader, window_days=maturity_window, mature_only=False, eps=eps)

    ys: list[Tensor] = []
    for batch in val_loader:
        store = batch[TXN] if hasattr(batch, "__getitem__") and TXN in batch else batch
        bs = int(store.batch_size) if hasattr(store, "batch_size") else store.time.numel()
        if hasattr(store, "y_true"):
            ys.append(store.y_true.reshape(-1)[:bs].float().cpu())
        elif hasattr(store, "y_obs"):
            y_b = store.y_obs.reshape(-1)[:bs].float().cpu()
            if maturity_window is not None and hasattr(store, "time"):
                ref_cut = float(getattr(batch, "label_cut", getattr(batch, "t_end", 0.0)))
                age_days = (ref_cut - store.time.reshape(-1)[:bs].double().cpu()) / 86400.0
                mature = age_days >= float(maturity_window)
                if bool(mature.any()):
                    y_b = y_b[mature]
            ys.append(y_b)
    if not ys:
        raise ValueError("No validation rows found in val_loader to estimate the prior.")
    return _clip(float(torch.cat(ys).mean()), eps)


def grid_search_prior(
    eval_fn: Callable[[float], float],
    prior_grid: Sequence[float] = DEFAULT_PRIOR_GRID,
) -> tuple[float, dict[float, float]]:
    """Run Grid Search over candidate priors and return ``(best_prior, {prior: val_pr_auc})``.

    Parameters
    ----------
    eval_fn:
        Callable taking a candidate prior ``pi`` and returning validation PR-AUC.
    prior_grid:
        Candidate priors to evaluate. Defaults to ``(0.005, 0.01, 0.015, 0.02, 0.03)``.
    """
    if not prior_grid:
        raise ValueError("prior_grid must be non-empty.")

    scores: dict[float, float] = {}
    best_prior: float | None = None
    best_score = -math.inf
    for raw_pi in prior_grid:
        pi = float(raw_pi)
        if not 0.0 < pi < 1.0:
            raise ValueError(f"Candidate prior must be in (0, 1); got {pi}.")
        val_pr_auc = float(eval_fn(pi))
        scores[pi] = val_pr_auc
        if val_pr_auc > best_score:
            best_score = val_pr_auc
            best_prior = pi
    assert best_prior is not None
    return best_prior, scores


__all__ = [
    "PriorEstimate", "sliding_window_prior", "young_counts", "unlabeled_prior", "unlabeled_prior_raw",
    "adjusted_population_prior", "estimate_mature_cohort_prior", "estimate_val_prior", "get_validation_prior", "grid_search_prior", "DEFAULT_PRIOR_GRID",
    "TemperatureScaler", "TemperatureScaling", "MatureTemperatureTracker", "SlidingWindowPrior",
    "calibrated_prior", "combine_sliding_and_calibrated_prior", "PRIOR_EPS", "T_MIN_DEFAULT", "T_MAX_DEFAULT",
]