#!/usr/bin/env python
"""CLI to measure oracle headroom over naive_bce from a benchmark results CSV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.headroom import compute_headroom


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute Oracle headroom over naive_bce.")
    p.add_argument(
        "--csv",
        default=str(REPO_ROOT / "results" / "benchmark_results.csv"),
        help="Path to benchmark_results.csv",
    )
    p.add_argument(
        "--delays",
        nargs="+",
        default=["delay_low", "delay_high", "delay_very_high"],
        help="Delay regimes to evaluate",
    )
    p.add_argument(
        "--metric",
        default="test_pr_auc",
        help="Metric column to aggregate (default: test_pr_auc)",
    )
    p.add_argument(
        "--out_json",
        default=None,
        help="Optional path to save headroom summary JSON",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = compute_headroom(args.csv, args.delays, metric=args.metric)

    print(f"Headroom ({args.metric}) from {args.csv}:")
    print(f"{'delay':<18} {'naive':>10} {'oracle':>10} {'headroom':>10}")
    print("-" * 52)
    for delay, vals in summary.items():
        print(
            f"{delay:<18} {vals['naive']:>10.4f} {vals['oracle']:>10.4f} {vals['headroom']:>+10.4f}"
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
