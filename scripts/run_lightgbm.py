#!/usr/bin/env python
"""Tabular LightGBM baseline on the same temporal split as the GNN (5 seeds, 3 delays).

Usage:
    python scripts/run_lightgbm.py --processed_root data/IEEE-CIS/processed_cap2000
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_xgboost import DEFAULT_DELAYS, DEFAULT_SEEDS, _extract_split, _score_dict

CSV_COLUMNS = [
    "run_id",
    "status",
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


def fit_and_eval_lightgbm(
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
    save_scores_path: Path | None = None,
) -> dict[str, Any]:
    """Fit LightGBM on delayed/oracle train labels, tune early stopping on val, score test once."""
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
    if save_scores_path is not None:
        save_scores_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_scores_path, scores=test_scores, y_true=y_te, amount=amt_te)

    best_iter = int(getattr(clf, "best_iteration_", clf.n_estimators))
    return _score_dict(
        y_va,
        val_scores,
        y_te,
        test_scores,
        amt_te,
        best_iter=best_iter,
        elapsed=elapsed,
        fpr=fpr,
        review_cost=review_cost,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LightGBM tabular baseline on the temporal split.")
    p.add_argument(
        "--processed_root",
        default=str(REPO_ROOT / "data" / "IEEE-CIS" / "processed_cap2000"),
        help="Directory containing delay_* folders with train.pt/val.pt/test.pt",
    )
    p.add_argument("--delays", nargs="+", default=DEFAULT_DELAYS)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--oracle", action="store_true", help="Train on y_true instead of y_obs")
    p.add_argument("--fpr", type=float, default=0.01)
    p.add_argument("--review_cost", type=float, default=0.0)
    p.add_argument("--scores_dir", default=None, help="Optional directory to save <run_id>_test_scores.npz")
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "results" / "lightgbm_results.csv"),
        help="Output CSV path",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.processed_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores_dir = Path(args.scores_dir) if args.scores_dir else None

    rows: list[dict[str, Any]] = []
    for delay in args.delays:
        pdir = root / delay
        if not (pdir / "train.pt").exists():
            print(f"[lightgbm_baseline] SKIP {delay}: missing {pdir / 'train.pt'}")
            continue
        x_tr, y_tr, _ = _extract_split(pdir / "train.pt", is_train=True, oracle=args.oracle)
        x_va, y_va, _ = _extract_split(pdir / "val.pt", is_train=False)
        x_te, y_te, amt_te = _extract_split(pdir / "test.pt", is_train=False)

        for seed in args.seeds:
            run_id = f"{delay}_lightgbm_{'oracle_' if args.oracle else ''}s{seed}"
            print(f"[lightgbm_baseline] running {run_id} ...")
            sp = (scores_dir / f"{run_id}_test_scores.npz") if scores_dir else None
            res = fit_and_eval_lightgbm(
                x_tr,
                y_tr,
                x_va,
                y_va,
                x_te,
                y_te,
                amt_te,
                seed=seed,
                fpr=args.fpr,
                review_cost=args.review_cost,
                save_scores_path=sp,
            )
            row = {
                "run_id": run_id,
                "status": "ok",
                "delay": delay,
                "model": "lightgbm",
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
    print(f"[lightgbm_baseline] saved {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
