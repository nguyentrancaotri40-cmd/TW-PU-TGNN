#!/usr/bin/env python
"""Tabular XGBoost & LightGBM baselines on the same temporal split as the GNN.

Usage (on Kaggle / GPU or CPU):
    python scripts/run_xgboost.py --processed_root data/IEEE-CIS/processed_cap2000
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import load_phase_graph
from src.eval import metrics as M
from src.graph.builder import TXN

DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_DELAYS = ["delay_low", "delay_high", "delay_very_high"]

CSV_COLUMNS = [
    "run_id",
    "delay",
    "model",
    "oracle",
    "seed",
    "n_train",
    "n_val",
    "n_test",
    "n_features",
    "best_iteration",
    "val_pr_auc",
    "val_roc_auc",
    "test_pr_auc",
    "test_roc_auc",
    "test_recall_at_fpr",
    "test_fpr_at_valthr",
    "test_efl",
    "test_efl_ratio",
    "train_seconds",
]


def _extract_split(
    pt_path: Path,
    *,
    is_train: bool,
    oracle: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load tabular features, target labels, and amounts for one temporal split."""
    data = load_phase_graph(pt_path, validate=False)
    store = data[TXN]
    mask = store.seed_mask.reshape(-1).bool()
    if is_train and hasattr(store, "in_train_view"):
        mask = mask & store.in_train_view.reshape(-1).bool()

    y_tensor = store.y_true if (not is_train or oracle) else store.y_obs
    y_all = y_tensor.reshape(-1)
    if not is_train or oracle:
        mask = mask & ((y_all == 0) | (y_all == 1))

    x = store.x[mask].detach().cpu().numpy().astype(np.float32)
    y = y_all[mask].detach().cpu().numpy().astype(np.int64)
    amount = store.amount.reshape(-1)[mask].detach().cpu().numpy().astype(np.float64)
    return x, y, amount


def _fit_and_eval_xgb(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    amt_te: np.ndarray,
    *,
    seed: int,
    fpr: float,
    review_cost: float,
) -> dict[str, Any]:
    import xgboost as xgb

    t0 = time.perf_counter()
    clf = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        verbose=False,
    )
    elapsed = time.perf_counter() - t0

    val_scores = clf.predict_proba(x_va)[:, 1]
    test_scores = clf.predict_proba(x_te)[:, 1]
    best_iter = int(getattr(clf, "best_iteration", clf.n_estimators))
    return _score_dict(
        y_va, val_scores, y_te, test_scores, amt_te,
        best_iter=best_iter, elapsed=elapsed, fpr=fpr, review_cost=review_cost,
    )


def _fit_and_eval_lgb(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    amt_te: np.ndarray,
    *,
    seed: int,
    fpr: float,
    review_cost: float,
) -> dict[str, Any]:
    import lightgbm as lgb

    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    elapsed = time.perf_counter() - t0

    val_scores = clf.predict_proba(x_va)[:, 1]
    test_scores = clf.predict_proba(x_te)[:, 1]
    best_iter = int(getattr(clf, "best_iteration_", clf.n_estimators))
    return _score_dict(
        y_va, val_scores, y_te, test_scores, amt_te,
        best_iter=best_iter, elapsed=elapsed, fpr=fpr, review_cost=review_cost,
    )


def _score_dict(
    y_va: np.ndarray,
    val_scores: np.ndarray,
    y_te: np.ndarray,
    test_scores: np.ndarray,
    amt_te: np.ndarray,
    *,
    best_iter: int,
    elapsed: float,
    fpr: float,
    review_cost: float,
) -> dict[str, Any]:
    val_summary = M.summarize_scores(y_va, val_scores, fpr=fpr)
    thr = float(val_summary["threshold_at_fpr"])
    test_pr = M.average_precision(y_te, test_scores)
    test_roc = M.roc_auc(y_te, test_scores)
    op = M.operating_point(y_te, test_scores, amt_te, thr, review_cost=review_cost)
    return {
        "best_iteration": best_iter,
        "val_pr_auc": float(val_summary["pr_auc"]),
        "val_roc_auc": float(val_summary["roc_auc"]),
        "test_pr_auc": float(test_pr),
        "test_roc_auc": float(test_roc),
        "test_recall_at_fpr": float(op["recall"]),
        "test_fpr_at_valthr": float(op["fpr"]),
        "test_efl": float(op["efl"]),
        "test_efl_ratio": float(op["efl_ratio"]),
        "train_seconds": float(elapsed),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run XGBoost and LightGBM tabular baselines.")
    p.add_argument(
        "--processed_root",
        default=str(REPO_ROOT / "data" / "IEEE-CIS" / "processed_cap2000"),
        help="Directory containing delay_* folders with train.pt/val.pt/test.pt",
    )
    p.add_argument("--delays", nargs="+", default=DEFAULT_DELAYS)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--models", nargs="+", choices=["xgboost", "lightgbm"], default=["xgboost", "lightgbm"])
    p.add_argument("--oracle", action="store_true", help="Train on y_true instead of y_obs")
    p.add_argument("--fpr", type=float, default=0.01)
    p.add_argument("--review_cost", type=float, default=0.0)
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "xgboost_results.csv"),
        help="Output CSV path",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.processed_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for delay in args.delays:
        pdir = root / delay
        if not (pdir / "train.pt").exists():
            print(f"[xgboost_baseline] SKIP {delay}: missing {pdir / 'train.pt'}")
            continue
        x_tr, y_tr, _ = _extract_split(pdir / "train.pt", is_train=True, oracle=args.oracle)
        x_va, y_va, _ = _extract_split(pdir / "val.pt", is_train=False)
        x_te, y_te, amt_te = _extract_split(pdir / "test.pt", is_train=False)

        for model_name in args.models:
            for seed in args.seeds:
                run_id = f"{delay}_{model_name}_{'oracle_' if args.oracle else ''}s{seed}"
                print(f"[xgboost_baseline] running {run_id} ...")
                fn = _fit_and_eval_xgb if model_name == "xgboost" else _fit_and_eval_lgb
                res = fn(
                    x_tr, y_tr, x_va, y_va, x_te, y_te, amt_te,
                    seed=seed, fpr=args.fpr, review_cost=args.review_cost,
                )
                row = {
                    "run_id": run_id,
                    "delay": delay,
                    "model": model_name,
                    "oracle": bool(args.oracle),
                    "seed": seed,
                    "n_train": int(x_tr.shape[0]),
                    "n_val": int(x_va.shape[0]),
                    "n_test": int(x_te.shape[0]),
                    "n_features": int(x_tr.shape[1]),
                    **res,
                }
                rows.append(row)
                print(
                    f"  -> val_pr_auc={row['val_pr_auc']:.4f} "
                    f"test_pr_auc={row['test_pr_auc']:.4f} "
                    f"test_roc_auc={row['test_roc_auc']:.4f} ({row['train_seconds']:.1f}s)"
                )

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[xgboost_baseline] saved {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
