#!/usr/bin/env python
"""Sweep lambda_pu in {0.1, 0.5, 1, 2, 5} on Validation (seed=42) and save results/sweep_lambda.csv."""
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from src.train.trainer import run_one
from src.train.utils import load_config

DEFAULT_LAMBDAS = [0.1, 0.5, 1.0, 2.0, 5.0]
CSV_COLUMNS = [
    "lambda_pu",
    "delay",
    "backbone",
    "seed",
    "best_epoch",
    "epochs_run",
    "early_stop_metric",
    "val_pr_auc",
    "val_roc_auc",
    "test_pr_auc",
    "test_roc_auc",
    "train_seconds",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep lambda_pu for tw_nndf on Validation.")
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    p.add_argument("--benchmark", default=str(REPO_ROOT / "configs" / "benchmark.yaml"))
    p.add_argument(
        "--processed_root",
        default=str(REPO_ROOT / "data" / "IEEE-CIS" / "processed_cap2000"),
    )
    p.add_argument("--delay", default="delay_high")
    p.add_argument("--backbone", default="sage")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "sweep_lambda.csv"))
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    base_cfg = load_config(args.config)
    bench = yaml.safe_load(Path(args.benchmark).read_text(encoding="utf-8"))["benchmark"]
    lam_delay = (bench.get("lam_by_delay") or {}).get(args.delay)

    pdir = Path(args.processed_root) / args.delay
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for lam_pu in args.lambdas:
        cfg = copy.deepcopy(base_cfg)
        tw = dict(cfg.get("loss", {}).get("tw_nndf") or {})
        tw["lambda_pu"] = float(lam_pu)
        tw.setdefault("use_age_aware", True)
        if lam_delay is not None:
            tw["lam"] = float(lam_delay)
        cfg.setdefault("loss", {})["tw_nndf"] = tw

        print(f"[sweep_lambda] running lambda_pu={lam_pu} delay={args.delay} seed={args.seed} ...")
        res = run_one(
            cfg,
            pdir,
            loss="tw_nndf",
            oracle=False,
            backbone=args.backbone,
            seed=args.seed,
            device=args.device,
        )
        r = res["row"]
        rows.append({
            "lambda_pu": float(lam_pu),
            "delay": args.delay,
            "backbone": args.backbone,
            "seed": args.seed,
            "best_epoch": r["best_epoch"],
            "epochs_run": r["epochs_run"],
            "early_stop_metric": r["early_stop_metric"],
            "val_pr_auc": r["val_pr_auc"],
            "val_roc_auc": r["val_roc_auc"],
            "test_pr_auc": r["test_pr_auc"],
            "test_roc_auc": r["test_roc_auc"],
            "train_seconds": r["train_seconds"],
        })

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    best = max(rows, key=lambda x: float(x["val_pr_auc"]))
    print(f"[sweep_lambda] saved {len(rows)} rows -> {out_path}")
    print(f"[sweep_lambda] optimal lambda_pu*={best['lambda_pu']} (val_pr_auc={best['val_pr_auc']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
