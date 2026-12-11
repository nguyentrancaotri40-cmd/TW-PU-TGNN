"""Train-only temperature calibration helpers for TW-PU-TGNN (anti-leakage by construction).

Anti-leakage contract
---------------------
* Only detached logits and 0/1 observed labels from mature TRAIN P/N rows (``age_days >= W``)
  are collected during training; validation/test rows and ``y_true`` never enter.
* ``MatureTemperatureTracker`` is a plain CPU helper (never in an optimizer) with a temperature
  floor ``T >= T_MIN_DEFAULT = 0.5`` to preserve gradient signal on U rows.
* All class-prior estimation logic (``SlidingWindowPrior``, ``sliding_window_prior``, etc.) has
  been removed because ``AgeAwarePULoss`` replaces class-prior estimation with ``c(age)``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

PRIOR_EPS: float = 1e-4
T_MIN_DEFAULT: float = 0.5
T_MAX_DEFAULT: float = 4.0


def _view_mask(ref: Tensor, in_train_view: Tensor | None) -> Tensor:
    if in_train_view is None:
        return torch.ones_like(ref, dtype=torch.bool)
    view = in_train_view.reshape(-1).bool()
    if view.numel() != ref.numel():
        raise ValueError("in_train_view must have the same length as the other inputs.")
    return view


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
    """Fits ``T`` on the maturity-masked subset of the TRAIN set (labels ``y_obs``), once per epoch."""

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
        self.last_raw_temperature: float | None = None
        self.floor_hits: int = 0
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
        z, y = z[:room], y[:room]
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


__all__ = [
    "TemperatureScaler",
    "TemperatureScaling",
    "MatureTemperatureTracker",
    "PRIOR_EPS",
    "T_MIN_DEFAULT",
    "T_MAX_DEFAULT",
]
