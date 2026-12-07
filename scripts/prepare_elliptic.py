#!/usr/bin/env python
"""Prepare Elliptic Bitcoin dataset into phase graphs (.pt) compatible with the IEEE-CIS pipeline.

Usage (from repo root):
    python scripts/prepare_elliptic.py --config configs/base.yaml --overwrite
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch_geometric
import yaml
from torch_geometric.data import HeteroData

from src.data.delay_simulator import DelayParams, assign_pnu_masks, pnu_diagnostics, simulate_delay
from src.data.elliptic_loader import load_elliptic_as_hetero
from src.data.ieee_loader import (
    AMOUNT_COL,
    DETECTION_COL,
    ID_COL,
    IN_TRAIN_VIEW_COL,
    PNU_COL,
    SECONDS_PER_DAY,
    TARGET_COL,
    TIME_COL,
    Y_OBS_COL,
)
from src.graph.builder import PNU_CODES, SPLIT_CODES, TXN, validate_phase_graph

DEFAULT_DELAYS: dict[str, dict[str, Any]] = {
    "delay_low": {
        "mode": "weibull",
        "maturity_window_days": 7,
        "params": {
            "shape": 1.3,
            "scale_days": 3.0,
            "amount_exponent": 0.0,
            "cap_days": 7,
            "min_delay_hours": 1.0,
            "seed": 42,
        },
    },
    "delay_high": {
        "mode": "weibull",
        "maturity_window_days": 30,
        "params": {
            "shape": 1.3,
            "scale_days": 12.0,
            "amount_exponent": 0.0,
            "cap_days": 30,
            "min_delay_hours": 1.0,
            "seed": 42,
        },
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare Elliptic Bitcoin dataset into .pt phase graphs.")
    p.add_argument("--data_dir", type=str, default=None, help="Raw Elliptic folder (default: elliptic.data_dir).")
    p.add_argument("--out_dir", type=str, default=None, help="Processed output root (default: elliptic.processed_dir).")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "base.yaml"))
    p.add_argument("--regimes", nargs="+", default=["delay_low", "delay_high"], help="Delay regimes to build.")
    p.add_argument("--overwrite", action="store_true", help="Replace existing output folders.")
    return p.parse_args()


def _resolve(path: str | None, fallback: str) -> Path:
    p = Path(path if path is not None else fallback)
    return p if p.is_absolute() else REPO_ROOT / p


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _sort_hetero_by_time(data: HeteroData, step_days: float = 1.0) -> HeteroData:
    """Ensure TXN nodes carry integer seconds `time` (1 step = step_days) and are sorted by `time`."""
    txn = data[TXN]
    if "time_step" in txn:
        steps = txn.time_step.reshape(-1).long()
    else:
        raw_t = txn.time.reshape(-1).long()
        steps = raw_t if int(raw_t.max()) <= 100 else (raw_t // int(round(step_days * SECONDS_PER_DAY)))

    time_sec = (steps.double() * float(step_days) * float(SECONDS_PER_DAY)).long()
    order = torch.argsort(time_sec, stable=True)
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(order.numel(), dtype=torch.long)

    out = HeteroData()
    out[TXN].x = txn.x[order].float()
    out[TXN].time = time_sec[order]
    out[TXN].time_step = steps[order]
    out[TXN].tid = (txn.tid[order] if "tid" in txn else torch.arange(order.numel(), dtype=torch.long)[order]).long()
    out[TXN].amount = (
        txn.amount[order].float() if "amount" in txn else torch.ones(order.numel(), dtype=torch.float32)
    )
    y_true = txn.y_true if "y_true" in txn else txn.y
    out[TXN].y_true = y_true.reshape(-1)[order].long()

    for nt in data.node_types:
        if nt == TXN:
            continue
        out[nt].num_nodes = int(data[nt].num_nodes)
        if "node_id" in data[nt]:
            out[nt].node_id = data[nt].node_id.clone()
        else:
            out[nt].node_id = torch.arange(int(data[nt].num_nodes), dtype=torch.long)

    for et in data.edge_types:
        src_t, rel, dst_t = et
        ei = data[et].edge_index.clone()
        if src_t == TXN:
            ei[0] = inv_order[ei[0]]
        if dst_t == TXN:
            ei[1] = inv_order[ei[1]]
        out[et].edge_index = ei

    # If Elliptic has only TXN->TXN edges and no entity node types, expose 'peer' entity nodes
    # so ModularTemporalGNN and validate_phase_graph work without modifying model code.
    if len(out.node_types) == 1 and (TXN, "to", TXN) in out.edge_types:
        ei = out[(TXN, "to", TXN)].edge_index
        n_txn = int(out[TXN].num_nodes)
        out["peer"].num_nodes = n_txn
        out["peer"].node_id = torch.arange(n_txn, dtype=torch.long)
        out[(TXN, "uses_peer", "peer")].edge_index = ei.clone()
        out[("peer", "rev_uses_peer", TXN)].edge_index = ei.flip(0)
        del out[(TXN, "to", TXN)]

    out.feature_names = list(getattr(data, "feature_names", [f"f_{i}" for i in range(out[TXN].x.size(1))]))
    return out


def _build_phase_graph(
    full: HeteroData,
    phase: str,
    df_pnu: pd.DataFrame,
    t_start: float,
    t_train: float,
    t_val: float,
    t_end: float,
) -> HeteroData:
    """Slice cumulative HeteroData for `phase` and attach P/N/U + causality attributes."""
    code = SPLIT_CODES[phase]
    txn_all = full[TXN]
    t_all = txn_all.time.numpy()
    split_all = np.where(t_all >= t_val, 2, np.where(t_all >= t_train, 1, 0)).astype(np.int64)
    keep_txn = split_all <= code
    keep_idx = np.flatnonzero(keep_txn)
    n_txn = int(keep_idx.size)

    txn_remap = np.full(t_all.shape[0], -1, dtype=np.int64)
    txn_remap[keep_idx] = np.arange(n_txn, dtype=np.int64)

    g = HeteroData()
    g.phase = phase
    g.t_start = float(t_start)
    g.t_train = float(t_train)
    g.t_val = float(t_val)
    g.t_end = float(t_end)
    g.label_cut = float(t_train)
    g.feature_names = list(full.feature_names)

    g[TXN].x = txn_all.x[keep_idx].clone()
    g[TXN].time = txn_all.time[keep_idx].clone()
    g[TXN].split = torch.from_numpy(split_all[keep_idx])
    y_phase = txn_all.y_true[keep_idx]
    # All phases: only seed labeled nodes (0 or 1); unknown (-1) nodes remain in graph as neighbor context.
    g[TXN].seed_mask = torch.from_numpy(split_all[keep_idx] == code) & ((y_phase == 0) | (y_phase == 1))
    g[TXN].tid = txn_all.tid[keep_idx].clone()
    g[TXN].amount = txn_all.amount[keep_idx].clone()
    g[TXN].y_true = y_phase.clone()

    sub_df = df_pnu.iloc[keep_idx]
    g[TXN].y_obs = torch.from_numpy(sub_df[Y_OBS_COL].to_numpy(dtype=np.int64))
    pnu_codes = sub_df[PNU_COL].astype(str).map(PNU_CODES).to_numpy(dtype=np.int64)
    g[TXN].pnu = torch.from_numpy(pnu_codes)
    g[TXN].detection_time = torch.from_numpy(sub_df[DETECTION_COL].to_numpy(dtype=np.float64))
    g[TXN].in_train_view = torch.from_numpy(sub_df[IN_TRAIN_VIEW_COL].to_numpy(dtype=bool))

    t_phase = g[TXN].time.numpy()
    for ent in [nt for nt in full.node_types if nt != TXN]:
        fkey = (TXN, f"uses_{ent}", ent)
        rkey = (ent, f"rev_uses_{ent}", TXN)
        if fkey not in full.edge_types:
            continue
        fe = full[fkey].edge_index.numpy()
        src_mapped = txn_remap[fe[0]]
        valid = src_mapped >= 0
        src_v = src_mapped[valid]
        dst_v = fe[1][valid]

        # Re-index entities present in this phase in first-seen order (or keep global ids compactly).
        unique_ent = np.unique(dst_v)
        n_ent = int(unique_ent.size)
        ent_remap = np.full(int(full[ent].num_nodes), -1, dtype=np.int64)
        ent_remap[unique_ent] = np.arange(n_ent, dtype=np.int64)
        dst_mapped = ent_remap[dst_v]

        ts = t_phase[src_v]
        first_seen = np.full(n_ent, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(first_seen, dst_mapped, ts)

        g[ent].num_nodes = n_ent
        g[ent].node_id = torch.from_numpy(unique_ent.astype(np.int64))
        g[ent].time = torch.from_numpy(first_seen)

        fe_t = torch.from_numpy(np.vstack([src_v, dst_mapped]).astype(np.int64))
        ts_t = torch.from_numpy(ts.astype(np.int64))
        g[fkey].edge_index = fe_t
        g[fkey].timestamp = ts_t
        g[rkey].edge_index = fe_t.flip(0)
        g[rkey].timestamp = ts_t.clone()

    validate_phase_graph(g)
    return g


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    ell_cfg = cfg.get("elliptic", {})

    data_dir = _resolve(args.data_dir, ell_cfg.get("data_dir", "data/Elliptic/raw"))
    out_root = _resolve(args.out_dir, ell_cfg.get("processed_dir", "data/Elliptic/processed"))

    split_cfg = ell_cfg.get("split", {})
    train_end_step = int(split_cfg.get("train_steps", [1, 34])[1])
    val_end_step = int(split_cfg.get("val_steps", [35, 40])[1])
    test_end_step = int(split_cfg.get("test_steps", [41, 49])[1])
    step_days = float(split_cfg.get("step_days", 1.0))

    t_start = 1.0 * step_days * SECONDS_PER_DAY
    t_train = float(train_end_step + 1) * step_days * SECONDS_PER_DAY
    t_val = float(val_end_step + 1) * step_days * SECONDS_PER_DAY
    t_end = float(test_end_step + 1) * step_days * SECONDS_PER_DAY

    print(f"[1/4] Loading Elliptic from {data_dir} ...")
    raw_hetero = load_elliptic_as_hetero(data_dir)
    full = _sort_hetero_by_time(raw_hetero, step_days=step_days)

    txn = full[TXN]
    steps_np = txn.time_step.numpy()
    n_train = int((steps_np <= train_end_step).sum())
    n_val = int(((steps_np > train_end_step) & (steps_np <= val_end_step)).sum())
    n_test = int((steps_np > val_end_step).sum())
    print(f"[2/4] Temporal split (steps 1-{train_end_step} / {train_end_step+1}-{val_end_step} / {val_end_step+1}-{test_end_step}):")
    print(f"      Train nodes = {n_train:,} | Val nodes = {n_val:,} | Test nodes = {n_test:,} | Total = {txn.num_nodes:,}")

    base_df = pd.DataFrame({
        ID_COL: txn.tid.numpy(),
        TIME_COL: txn.time.numpy(),
        TARGET_COL: txn.y_true.numpy(),
        AMOUNT_COL: txn.amount.numpy(),
    })
    amount_ref = float(base_df.loc[base_df[TIME_COL] < t_train, AMOUNT_COL].median())

    delays_cfg = ell_cfg.get("delays", DEFAULT_DELAYS)
    entity_stats = {
        nt: {"vocab_size_all_phases": int(full[nt].num_nodes)}
        for nt in full.node_types
        if nt != TXN
    }

    expected_n_fraud_true: int | None = None
    for regime in args.regimes:
        if regime not in delays_cfg:
            raise KeyError(f"Delay regime '{regime}' not found in config/defaults.")
        delay_cfg = copy.deepcopy(delays_cfg[regime])
        out_dir = out_root / regime
        if out_dir.exists() and any(out_dir.iterdir()):
            if not args.overwrite:
                sys.exit(f"Output folder {out_dir} is not empty. Use --overwrite to replace it.")
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        params = dict(delay_cfg.get("params", {}))
        DelayParams.from_dict(params).validate(delay_cfg["mode"])
        if float(params.get("amount_exponent", 0.0)) > 0 and params.get("amount_ref") is None:
            params["amount_ref"] = amount_ref

        df_delayed = simulate_delay(base_df, t_train, mode=delay_cfg["mode"], params=params)
        df_pnu = assign_pnu_masks(df_delayed, t_train, maturity_window_days=delay_cfg.get("maturity_window_days"))
        diag = pnu_diagnostics(df_pnu)
        if expected_n_fraud_true is None:
            expected_n_fraud_true = int(diag["n_fraud_true"])
        else:
            assert int(diag["n_fraud_true"]) == expected_n_fraud_true, (
                f"Invariant violated: n_fraud_true={diag['n_fraud_true']} in {regime} != {expected_n_fraud_true}"
            )

        print(f"[3/4] Regime={regime} (W={delay_cfg.get('maturity_window_days')}d): "
              f"Train P={diag['n_P']:,}, N={diag['n_N']:,}, U={diag['n_U']:,} "
              f"({diag['share_U_%']:.1f}% U) | hidden_fraud={diag['n_fraud_hidden']:,}")

        graph_summary: dict[str, Any] = {}
        for phase in ("train", "val", "test"):
            g = _build_phase_graph(full, phase, df_pnu, t_start, t_train, t_val, t_end)
            path = out_dir / f"{phase}.pt"
            torch.save(g, path)
            size_mb = path.stat().st_size / 1e6
            graph_summary[phase] = {
                "n_transactions": int(g[TXN].num_nodes),
                "n_seeds": int(g[TXN].seed_mask.sum()),
                "entity_nodes": {nt: int(g[nt].num_nodes) for nt in g.node_types if nt != TXN},
                "edges": {"/".join(et): int(g[et].edge_index.size(1)) for et in g.edge_types},
                "file_mb": round(size_mb, 1),
            }
            print(f"      saved {phase}.pt: total_nodes={graph_summary[phase]['n_transactions']:,}, "
                  f"seeds={graph_summary[phase]['n_seeds']:,} ({size_mb:.1f} MB)")

        regime_cfg = copy.deepcopy(cfg)
        regime_cfg["delay"] = delay_cfg
        meta = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": "elliptic",
            "config": regime_cfg,
            "maturity_window_days": delay_cfg.get("maturity_window_days"),
            "n_P": diag["n_P"],
            "n_N": diag["n_N"],
            "n_U": diag["n_U"],
            "boundaries": {
                "t_start": t_start,
                "t_train": t_train,
                "t_val": t_val,
                "t_end": t_end,
                "t_train_day": t_train / SECONDS_PER_DAY,
                "t_val_day": t_val / SECONDS_PER_DAY,
            },
            "amount_ref_train_median": amount_ref,
            "pnu_train_diagnostics": diag,
            "feature_dim": int(full[TXN].x.size(1)),
            "entity_stats": entity_stats,
            "graphs": graph_summary,
            "versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_geometric": torch_geometric.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
        }
        (out_dir / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")
        print(f"[4/4] Wrote meta.json to {out_dir} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
