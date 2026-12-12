#!/usr/bin/env python
"""Paired bootstrap comparison (TW-nnDF vs Naive BCE) from saved test_scores.npz files."""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import metrics as M

_RUN_ID_RE = re.compile(
    r"^(?P<delay>.+?)_(?P<loss>naive_bce|maturity_mask|delay_ipw|tw_nndf|oracle)_(?P<backbone>sage|gat)_(?:gru|nogru)_(?:lp|nolp)_s(?P<seed>\d+)$"
)

CSV_COLUMNS = [
    "delay",
    "backbone",
    "seed",
    "metric",
    "naive_mean",
    "twnndf_mean",
    "delta_mean",
    "effect_size",
    "ci95_low",
    "ci95_high",
    "p_value",
    "p_holm",
    "n_boot",
]


def paired_bootstrap(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    metric_fn: Any,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap of ``metric_fn(y, b) - metric_fn(y, a)``."""
    rng = np.random.default_rng(seed)
    n = int(y_true.size)
    base_a = float(metric_fn(y_true, scores_a))
    base_b = float(metric_fn(y_true, scores_b))

    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            diffs[i] = base_b - base_a
            continue
        diffs[i] = float(metric_fn(yb, scores_b[idx])) - float(metric_fn(yb, scores_a[idx]))

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value around 0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    sd = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0
    eff = float(np.mean(diffs) / sd) if sd > 1e-12 else 0.0
    return {
        "naive_mean": base_a,
        "twnndf_mean": base_b,
        "delta_mean": float(np.mean(diffs)),
        "effect_size": eff,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_value": p_val,
    }


def _collect_npz(scores_dirs: Sequence[Path]) -> dict[tuple[str, str, int, str], Path]:
    found: dict[tuple[str, str, int, str], Path] = {}
    for sdir in scores_dirs:
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*_test_scores.npz")):
            rid = p.name[: -len("_test_scores.npz")]
            m = _RUN_ID_RE.match(rid)
            if not m:
                continue
            key = (m.group("delay"), m.group("backbone"), int(m.group("seed")), m.group("loss"))
            found[key] = p
    return found


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired bootstrap TW-nnDF vs Naive BCE from test_scores.npz.")
    p.add_argument(
        "--scores_dirs",
        nargs="+",
        default=[str(REPO_ROOT / "results" / "runs")],
        help="Directories containing <run_id>_test_scores.npz files",
    )
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "paired_bootstrap_report.csv"),
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    files = _collect_npz([Path(d) for d in args.scores_dirs])

    pairs = sorted({(d, bb, s) for (d, bb, s, loss) in files if loss in ("naive_bce", "tw_nndf")})
    rows: list[dict[str, Any]] = []
    for delay, bb, seed in pairs:
        p_naive = files.get((delay, bb, seed, "naive_bce"))
        p_tw = files.get((delay, bb, seed, "tw_nndf"))
        if p_naive is None or p_tw is None:
            continue
        d_naive = np.load(p_naive)
        d_tw = np.load(p_tw)
        y_true = d_naive["y_true"]
        for metric_name, fn in (("pr_auc", M.average_precision), ("roc_auc", M.roc_auc)):
            res = paired_bootstrap(
                y_true,
                d_naive["scores"],
                d_tw["scores"],
                fn,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            rows.append({
                "delay": delay,
                "backbone": bb,
                "seed": seed,
                "metric": metric_name,
                **res,
                "n_boot": args.n_boot,
            })

    # Holm-Bonferroni step-down adjustment across all paired tests (per metric)
    for metric_name in ("pr_auc", "roc_auc"):
        idxs = [i for i, r in enumerate(rows) if r["metric"] == metric_name]
        m = len(idxs)
        order = sorted(idxs, key=lambda idx: float(rows[idx]["p_value"]))
        running_max = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, (m - rank) * float(rows[idx]["p_value"]))
            running_max = max(running_max, adj)
            rows[idx]["p_holm"] = running_max

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[paired_bootstrap] wrote {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
