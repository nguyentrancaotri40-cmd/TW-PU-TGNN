#!/usr/bin/env python
"""Ablation study, prior grid search, and nnPU hyperparameter sweep for TW-PU-TGNN.

Runs:
  1. Component ablations:
     - tw_nndf_full       : Full Hybrid TW-nnDF (Maturity-Masked BCE + nnPU + calibration)
     - maturity_only      : Maturity-Masked BCE only (no nnPU)
     - nnpu_only          : nnPU only (TimeWindowNNDFLoss, no maturity mask)
     - maturity_tau_{7,15,30} : Effect of maturity threshold tau (W in days)
     - window_span_{7,14,30}  : Effect of sliding time-window span (days)
  2. Prior grid search (--mode prior_grid / all):
     Uses ``src.losses.calibration.grid_search_prior`` over {0.005, 0.01, 0.015, 0.02, 0.03}.
  3. nnPU hyperparameter sweep (--mode sweep / all):
     Sweeps ``lambda_pu``, ``lr_nnpu_head``, and ``warmup_epochs`` from ``configs/benchmark_v2_probe.yaml``.

Usage:
    python scripts/run_ablation.py --dry_run
    python scripts/run_ablation.py --delay delay_high --backbone sage --device cuda
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import itertools
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from src.losses.calibration import DEFAULT_PRIOR_GRID, grid_search_prior
from src.train.trainer import run_one
from src.train.utils import jsonable, load_config

ABLATION_COLUMNS = [
    "ablation_id", "category", "status", "delay", "backbone", "seed",
    "loss", "variant", "prior_override", "lambda_pu", "lr_nnpu_head",
    "nnpu_warmup_epochs", "maturity_window_days", "prior_span_days",
    "best_epoch", "val_pr_auc", "val_roc_auc",
    "test_pr_auc", "test_roc_auc", "test_recall_at_fpr", "test_efl_ratio",
    "nndf_prior", "prior_source", "wall_seconds", "finished_utc", "error",
]


@dataclass(frozen=True)
class AblationSpec:
    ablation_id: str
    category: str
    delay: str
    backbone: str
    seed: int
    loss: str
    variant: str | None = None
    prior: float | None = None
    lambda_pu: float | None = None
    lr_nnpu_head: float | None = None
    nnpu_warmup_epochs: int = 0
    maturity_window_days: float | None = None
    prior_span_days: float | None = None


def build_ablation_specs(
    delay: str,
    backbone: str,
    seeds: list[int],
    bench_cfg: Mapping[str, Any],
    mode: str = "ablation",
) -> list[AblationSpec]:
    specs: list[AblationSpec] = []

    if mode in ("ablation", "all"):
        for seed in seeds:
            # 1. TW-nnDF (full)
            specs.append(AblationSpec(
                ablation_id=f"tw_nndf_full_{delay}_{backbone}_s{seed}",
                category="component",
                delay=delay, backbone=backbone, seed=seed,
                loss="tw_nndf", variant="hybrid",
            ))
            # 2. Maturity-only (mask only, no nnPU)
            specs.append(AblationSpec(
                ablation_id=f"maturity_only_{delay}_{backbone}_s{seed}",
                category="component",
                delay=delay, backbone=backbone, seed=seed,
                loss="maturity_mask", variant=None,
            ))
            # 3. nnPU-only (no mask, nnPU only)
            specs.append(AblationSpec(
                ablation_id=f"nnpu_only_{delay}_{backbone}_s{seed}",
                category="component",
                delay=delay, backbone=backbone, seed=seed,
                loss="tw_nndf", variant="pu_only",
            ))
            # 4. Effect of maturity threshold tau (W = 7, 15, 30 days)
            for tau in (7.0, 15.0, 30.0):
                specs.append(AblationSpec(
                    ablation_id=f"tau_{int(tau)}d_{delay}_{backbone}_s{seed}",
                    category="maturity_tau",
                    delay=delay, backbone=backbone, seed=seed,
                    loss="tw_nndf", variant="hybrid", maturity_window_days=tau,
                ))
            # 5. Effect of sliding time window size (span = 7, 14, 30 days)
            for span in (7.0, 14.0, 30.0):
                specs.append(AblationSpec(
                    ablation_id=f"span_{int(span)}d_{delay}_{backbone}_s{seed}",
                    category="window_size",
                    delay=delay, backbone=backbone, seed=seed,
                    loss="tw_nndf", variant="hybrid", prior_span_days=span,
                ))

    if mode in ("sweep", "all"):
        sweep = bench_cfg.get("benchmark", {}).get("nnpu_sweep", {})
        lambdas = [float(x) for x in sweep.get("lambda_pu", [0.1, 0.3, 0.5])]
        lrs = [float(x) for x in sweep.get("lr_nnpu_head", [0.0005, 0.001, 0.003])]
        warmups = [int(x) for x in sweep.get("warmup_epochs", [0, 2, 5])]
        for seed in seeds:
            for lam, lr_h, wu in itertools.product(lambdas, lrs, warmups):
                specs.append(AblationSpec(
                    ablation_id=f"sweep_lam{lam:g}_lrh{lr_h:g}_wu{wu}_{delay}_{backbone}_s{seed}",
                    category="nnpu_sweep",
                    delay=delay, backbone=backbone, seed=seed,
                    loss="tw_nndf", variant="hybrid",
                    lambda_pu=lam, lr_nnpu_head=lr_h, nnpu_warmup_epochs=wu,
                ))

    return specs


def prepare_run_cfg(base_cfg: Mapping[str, Any], spec: AblationSpec) -> dict[str, Any]:
    cfg = copy.deepcopy(dict(base_cfg))
    if spec.loss == "tw_nndf":
        tw_cfg = dict(cfg.setdefault("loss", {}).get("tw_nndf") or {})
        if spec.variant is not None:
            tw_cfg["variant"] = spec.variant
        if spec.lambda_pu is not None:
            tw_cfg["lambda_pu"] = float(spec.lambda_pu)
        if spec.prior_span_days is not None:
            tw_cfg["prior_span_days"] = float(spec.prior_span_days)
        cfg["loss"]["tw_nndf"] = tw_cfg
    return cfg


def append_ablation_row(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_COLUMNS, extrasaction="ignore", restval="")
        if is_new:
            writer.writeheader()
        writer.writerow(jsonable(dict(row)))
        f.flush()
        os.fsync(f.fileno())


def load_done_ids(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {r["ablation_id"] for r in csv.DictReader(f) if r.get("status") == "ok"}


def execute_spec(
    spec: AblationSpec,
    base_cfg: Mapping[str, Any],
    processed_dir: Path,
    device: str,
    max_train_batches: int | None = None,
) -> dict[str, Any]:
    cfg = prepare_run_cfg(base_cfg, spec)
    t0 = time.perf_counter()
    res = run_one(
        cfg,
        processed_dir,
        loss=spec.loss,
        backbone=spec.backbone,
        use_temporal=False,
        seed=spec.seed,
        prior=spec.prior,
        lr_nnpu_head=spec.lr_nnpu_head,
        nnpu_warmup_epochs=spec.nnpu_warmup_epochs,
        maturity_window_days=spec.maturity_window_days,
        device=device,
        max_train_batches=max_train_batches,
    )
    wall = time.perf_counter() - t0
    row, info = res["row"], res["details"]["info"]
    return {
        "ablation_id": spec.ablation_id,
        "category": spec.category,
        "status": "ok",
        "delay": spec.delay,
        "backbone": spec.backbone,
        "seed": spec.seed,
        "loss": spec.loss,
        "variant": spec.variant or "",
        "prior_override": spec.prior if spec.prior is not None else "",
        "lambda_pu": spec.lambda_pu if spec.lambda_pu is not None else info.get("lambda_pu", ""),
        "lr_nnpu_head": spec.lr_nnpu_head if spec.lr_nnpu_head is not None else "",
        "nnpu_warmup_epochs": spec.nnpu_warmup_epochs,
        "maturity_window_days": spec.maturity_window_days if spec.maturity_window_days is not None else info.get("maturity_window_days", ""),
        "prior_span_days": spec.prior_span_days if spec.prior_span_days is not None else "",
        "best_epoch": row["best_epoch"],
        "val_pr_auc": row["val_pr_auc"],
        "val_roc_auc": row["val_roc_auc"],
        "test_pr_auc": row["test_pr_auc"],
        "test_roc_auc": row["test_roc_auc"],
        "test_recall_at_fpr": row["test_recall_at_fpr"],
        "test_efl_ratio": row["test_efl_ratio"],
        "nndf_prior": info.get("prior", ""),
        "prior_source": info.get("prior_source", ""),
        "wall_seconds": round(wall, 2),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "error": "",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run TW-PU-TGNN ablation study and nnPU sweeps.")
    p.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "base.yaml")
    p.add_argument("--bench_config", type=Path, default=REPO_ROOT / "configs" / "benchmark.yaml")
    p.add_argument("--dataset", choices=("ieee", "elliptic"), default="ieee")
    p.add_argument("--processed_root", type=Path, default=None,
                   help="Explicit processed root (default: data/IEEE-CIS/processed_nocap for ieee).")
    p.add_argument("--delay", type=str, default="delay_high")
    p.add_argument("--backbone", type=str, default="sage", choices=("sage", "gat"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--mode", type=str, default="ablation", choices=("ablation", "prior_grid", "sweep", "all"))
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "ablation_results.csv")
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    base_cfg = load_config(args.config)
    bench_cfg = yaml.safe_load(args.bench_config.read_text(encoding="utf-8"))
    if args.processed_root is not None:
        proc_root = args.processed_root
    elif args.dataset == "elliptic":
        proc_root = REPO_ROOT / "data" / "Elliptic" / "processed"
    else:
        proc_root = REPO_ROOT / "data" / "IEEE-CIS" / "processed_nocap"
    processed_dir = proc_root / args.delay

    specs = build_ablation_specs(args.delay, args.backbone, args.seeds, bench_cfg, mode=args.mode)
    done = load_done_ids(args.results)
    pending = [s for s in specs if s.ablation_id not in done]

    print(f"[ablation] mode={args.mode} delay={args.delay} backbone={args.backbone} "
          f"total={len(specs)} done={len(done)} pending={len(pending)}")

    if args.dry_run:
        for s in pending:
            print(f"  DRY-RUN: {s.ablation_id} ({s.category}) loss={s.loss} variant={s.variant} "
                  f"lam={s.lambda_pu} lr_head={s.lr_nnpu_head} wu={s.nnpu_warmup_epochs} "
                  f"tau={s.maturity_window_days} span={s.prior_span_days}")
        if args.mode in ("prior_grid", "all"):
            grid = bench_cfg.get("benchmark", {}).get("nnpu_sweep", {}).get("prior_grid", list(DEFAULT_PRIOR_GRID))
            print(f"  DRY-RUN prior_grid: {grid}")
        return

    for spec in pending:
        print(f"\n>>> Running {spec.ablation_id} ...")
        try:
            row = execute_spec(spec, base_cfg, processed_dir, args.device, args.max_train_batches)
            append_ablation_row(args.results, row)
            print(f"<<< Done {spec.ablation_id}: val_pr_auc={row['val_pr_auc']:.4f} "
                  f"test_pr_auc={row['test_pr_auc']:.4f} efl={row['test_efl_ratio']:.4f}")
        except Exception as exc:
            traceback.print_exc()
            append_ablation_row(args.results, {
                "ablation_id": spec.ablation_id, "category": spec.category, "status": "failed",
                "delay": spec.delay, "backbone": spec.backbone, "seed": spec.seed,
                "loss": spec.loss, "variant": spec.variant or "",
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "error": repr(exc),
            })
        finally:
            gc.collect()

    if args.mode in ("prior_grid", "all"):
        grid = bench_cfg.get("benchmark", {}).get("nnpu_sweep", {}).get("prior_grid", list(DEFAULT_PRIOR_GRID))
        for seed in args.seeds:
            def _eval_prior(pi: float, _seed: int = seed) -> float:
                s = AblationSpec(
                    ablation_id=f"prior_grid_{pi:g}_{args.delay}_{args.backbone}_s{_seed}",
                    category="prior_grid",
                    delay=args.delay, backbone=args.backbone, seed=_seed,
                    loss="tw_nndf", variant="hybrid", prior=pi,
                )
                if s.ablation_id in load_done_ids(args.results):
                    with args.results.open(newline="", encoding="utf-8") as f:
                        for r in csv.DictReader(f):
                            if r["ablation_id"] == s.ablation_id:
                                return float(r["val_pr_auc"])
                row = execute_spec(s, base_cfg, processed_dir, args.device, args.max_train_batches)
                append_ablation_row(args.results, row)
                return float(row["val_pr_auc"])

            best_pi, scores = grid_search_prior(_eval_prior, prior_grid=grid)
            print(f"[prior_grid seed={seed}] best_prior={best_pi} scores={scores}")


if __name__ == "__main__":
    main()
