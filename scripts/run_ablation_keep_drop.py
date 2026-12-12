#!/usr/bin/env python
"""Factorial ablation {drop, keep} x {masked (A1), PU (A3)} (RQF-04).

Runs the 4 configurations:
  * A1-drop : maturity_mask + ablation_keep_nodes=drop
  * A1-keep : maturity_mask + ablation_keep_nodes=keep
  * A3-drop : tw_nndf       + ablation_keep_nodes=drop
  * A3-keep : tw_nndf       + ablation_keep_nodes=keep
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.utils import deep_update, jsonable, load_config, write_json

FACTORIAL_CONFIGS: tuple[tuple[str, str, str], ...] = (
    ("A1-drop", "maturity_mask", "drop"),
    ("A1-keep", "maturity_mask", "keep"),
    ("A3-drop", "tw_nndf", "drop"),
    ("A3-keep", "tw_nndf", "keep"),
)

CSV_COLUMNS: list[str] = [
    "run_id",
    "status",
    "config_name",
    "delay",
    "loss",
    "ablation_keep_nodes",
    "backbone",
    "seed",
    "best_epoch",
    "epochs_run",
    "early_stop_metric",
    "val_pr_auc",
    "val_roc_auc",
    "test_pr_auc",
    "test_roc_auc",
    "test_recall_at_fpr",
    "test_efl_ratio",
    "lam",
    "train_seconds",
    "wall_seconds",
    "error",
]


@dataclass(frozen=True)
class AblationSpec:
    config_name: str
    delay: str
    loss: str
    keep_mode: str
    backbone: str
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.delay}_{self.config_name}_{self.backbone}_s{self.seed}"


def build_ablation_plan(
    delays: Sequence[str],
    seeds: Sequence[int],
    backbone: str,
) -> list[AblationSpec]:
    plan: list[AblationSpec] = []
    for delay in delays:
        for cname, loss, keep_mode in FACTORIAL_CONFIGS:
            for seed in seeds:
                plan.append(
                    AblationSpec(
                        config_name=cname,
                        delay=delay,
                        loss=loss,
                        keep_mode=keep_mode,
                        backbone=backbone,
                        seed=int(seed),
                    )
                )
    return plan


def _read_ok_ids(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {r["run_id"] for r in csv.DictReader(f) if r.get("status") == "ok"}


def _append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore", restval="")
        if is_new:
            writer.writeheader()
        writer.writerow(jsonable(row))
        f.flush()
        os.fsync(f.fileno())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 2x2 factorial ablation {drop, keep} x {A1, A3}.")
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    p.add_argument("--dataset", choices=["ieee", "elliptic"], default="ieee")
    p.add_argument("--processed_root", default=None)
    p.add_argument("--delays", nargs="+", default=["delay_low", "delay_high", "delay_very_high"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--backbone", default="sage")
    p.add_argument("--device", default="auto")
    p.add_argument("--max_hours", type=float, default=None)
    p.add_argument("--out", default=str(REPO_ROOT / "results" / "ablation_keep_drop.csv"))
    p.add_argument("--details_dir", default=str(REPO_ROOT / "results" / "ablation_keep_drop_runs"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    max_batches = None
    if args.smoke:
        cfg = deep_update(cfg, {"train": {"epochs": 2, "warmup_epochs": 1}})
        max_batches = 20

    if args.processed_root is not None:
        root = Path(args.processed_root)
    elif args.dataset == "elliptic":
        rel = cfg.get("elliptic", {}).get("processed_dir", "data/Elliptic/processed")
        root = Path(rel) if Path(rel).is_absolute() else REPO_ROOT / rel
    else:
        rel = cfg.get("paths", {}).get("processed_dir", "data/IEEE-CIS/processed_cap2000")
        root = Path(rel) if Path(rel).is_absolute() else REPO_ROOT / rel

    plan = build_ablation_plan(args.delays, args.seeds, args.backbone)
    out_path = Path(args.out)
    details_dir = Path(args.details_dir)
    ok_ids = _read_ok_ids(out_path)
    todo = [s for s in plan if s.run_id not in ok_ids]

    print(f"[ablation_keep_drop] plan={len(plan)} done={len(plan) - len(todo)} to_run={len(todo)} root={root}")
    if args.dry_run:
        for s in todo[:8]:
            print(f"  {s.run_id}: loss={s.loss}, keep_nodes={s.keep_mode}")
        return 0

    from src.train.trainer import run_one

    t_start = time.monotonic()
    walls: list[float] = []
    n_ok = n_fail = 0
    for i, spec in enumerate(todo, 1):
        if args.max_hours is not None and walls and (time.monotonic() - t_start) + max(walls) > args.max_hours * 3600.0:
            print(f"[ablation_keep_drop] max_hours={args.max_hours} reached; stopping cleanly.")
            break
        print(f"[ablation_keep_drop] ({i}/{len(todo)}) {spec.run_id}")
        pdir = root / spec.delay
        t0 = time.monotonic()
        try:
            res = run_one(
                copy.deepcopy(cfg),
                pdir,
                loss=spec.loss,
                oracle=False,
                backbone=spec.backbone,
                seed=spec.seed,
                ablation_keep_nodes=spec.keep_mode,
                device=args.device,
                max_train_batches=max_batches,
            )
            wall = time.monotonic() - t0
            walls.append(wall)
            r = res["row"]
            det = res["details"]
            write_json(details_dir / f"{spec.run_id}.json", det)
            row = {
                "run_id": spec.run_id,
                "status": "ok",
                "config_name": spec.config_name,
                "delay": spec.delay,
                "loss": spec.loss,
                "ablation_keep_nodes": spec.keep_mode,
                "backbone": spec.backbone,
                "seed": spec.seed,
                "best_epoch": r["best_epoch"],
                "epochs_run": r["epochs_run"],
                "early_stop_metric": r["early_stop_metric"],
                "val_pr_auc": r["val_pr_auc"],
                "val_roc_auc": r["val_roc_auc"],
                "test_pr_auc": r["test_pr_auc"],
                "test_roc_auc": r["test_roc_auc"],
                "test_recall_at_fpr": r["test_recall_at_fpr"],
                "test_efl_ratio": r["test_efl_ratio"],
                "lam": det.get("info", {}).get("lam"),
                "train_seconds": r["train_seconds"],
                "wall_seconds": wall,
                "error": "",
            }
            n_ok += 1
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            wall = time.monotonic() - t0
            print(traceback.format_exc())
            row = {
                "run_id": spec.run_id,
                "status": "failed",
                "config_name": spec.config_name,
                "delay": spec.delay,
                "loss": spec.loss,
                "ablation_keep_nodes": spec.keep_mode,
                "backbone": spec.backbone,
                "seed": spec.seed,
                "wall_seconds": wall,
                "error": f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300],
            }
            n_fail += 1
        _append_row(out_path, row)
        gc.collect()

    print(f"[ablation_keep_drop] finished: ok={n_ok} failed={n_fail} -> {out_path}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
