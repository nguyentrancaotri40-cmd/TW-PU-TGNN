"""Measure oracle headroom over naive_bce across delay regimes from benchmark CSV."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd


def _is_oracle_mask(df: pd.DataFrame) -> pd.Series:
    """Identify oracle rows whether encoded in ``loss`` or ``oracle`` column."""
    mask = df["loss"].astype(str).eq("oracle")
    if "oracle" in df.columns:
        oracle_col = df["oracle"].astype(str).str.strip().str.lower().isin(("true", "1"))
        mask = mask | oracle_col
    return mask


def compute_headroom(
    csv_path: str | Path,
    delays: Sequence[str],
    metric: str = "test_pr_auc",
) -> dict[str, dict[str, float]]:
    """Compute mean ``naive_bce``, mean ``oracle``, and ``oracle - naive`` headroom per delay.

    Args:
        csv_path: Path to benchmark results CSV.
        delays: Delay regime names (e.g. ``["delay_low", "delay_high", "delay_very_high"]``).
        metric: Numeric metric column to aggregate (default ``"test_pr_auc"``).

    Returns:
        Mapping ``{delay: {"naive": mean_naive, "oracle": mean_oracle, "headroom": mean_oracle - mean_naive}}``.
    """
    df = pd.read_csv(csv_path)
    required = {"delay", "loss", metric}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns in {csv_path}: {sorted(missing)}")

    if "status" in df.columns:
        df = df[df["status"].astype(str).eq("ok")]

    df = df.copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    is_oracle = _is_oracle_mask(df)
    is_naive = df["loss"].astype(str).eq("naive_bce") & (~is_oracle)

    out: dict[str, dict[str, float]] = {}
    for delay in delays:
        sub_delay = df["delay"].astype(str).eq(str(delay))
        naive_vals = df.loc[sub_delay & is_naive, metric].dropna()
        oracle_vals = df.loc[sub_delay & is_oracle, metric].dropna()

        mean_naive = float(naive_vals.mean()) if not naive_vals.empty else float("nan")
        mean_oracle = float(oracle_vals.mean()) if not oracle_vals.empty else float("nan")
        headroom = (
            mean_oracle - mean_naive
            if not naive_vals.empty and not oracle_vals.empty
            else float("nan")
        )
        out[str(delay)] = {
            "naive": mean_naive,
            "oracle": mean_oracle,
            "headroom": float(headroom),
        }
    return out


__all__ = ["compute_headroom"]
