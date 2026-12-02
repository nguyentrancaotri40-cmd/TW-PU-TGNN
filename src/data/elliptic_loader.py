from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from torch_geometric.datasets import EllipticBitcoinDataset

# CẢNH BÁO: Elliptic gốc có temporal leakage trong aggregated features. Chỉ dùng 93 cột local features để đảm bảo causal.
NUM_LOCAL_FEATURES = 93
LABEL_MAP = {"1": 1, "2": 0, "unknown": -1}
TXN = "transaction"
EDGE_TYPE = (TXN, "to", TXN)


def load_elliptic_as_hetero(root: str | Path = "./data/Elliptic") -> HeteroData:
    root_path = Path(root)
    if root_path.name == "raw" and root_path.is_dir():
        raw_dir = root_path
        ds_root = root_path.parent
    else:
        ds_root = root_path
        raw_dir = root_path / "raw"

    feat_path = raw_dir / "elliptic_txs_features.csv"
    cls_path = raw_dir / "elliptic_txs_classes.csv"
    edge_path = raw_dir / "elliptic_txs_edgelist.csv"

    if not (feat_path.exists() and cls_path.exists() and edge_path.exists()):
        EllipticBitcoinDataset(root=str(ds_root))

    feat_df = pd.read_csv(feat_path, header=None)
    cls_df = pd.read_csv(cls_path)
    edge_df = pd.read_csv(edge_path)

    tx_ids = feat_df.iloc[:, 0].to_numpy(dtype=np.int64)
    time_steps = feat_df.iloc[:, 1].to_numpy(dtype=np.int64)
    # CẢNH BÁO: Elliptic gốc có temporal leakage trong aggregated features. Chỉ dùng 93 cột local features để đảm bảo causal.
    x_local = feat_df.iloc[:, 2 : 2 + NUM_LOCAL_FEATURES].to_numpy(dtype=np.float32)

    cls_map = dict(zip(cls_df["txId"].astype(np.int64), cls_df["class"].astype(str)))
    y = np.array([LABEL_MAP.get(cls_map.get(int(tid), "unknown"), -1) for tid in tx_ids], dtype=np.int64)

    id_to_idx = pd.Series(np.arange(len(tx_ids), dtype=np.int64), index=tx_ids)
    src = id_to_idx.reindex(edge_df["txId1"].to_numpy(dtype=np.int64)).to_numpy()
    dst = id_to_idx.reindex(edge_df["txId2"].to_numpy(dtype=np.int64)).to_numpy()
    valid = (~np.isnan(src)) & (~np.isnan(dst))
    edge_index = torch.tensor(
        np.vstack([src[valid].astype(np.int64), dst[valid].astype(np.int64)]),
        dtype=torch.long,
    )

    data = HeteroData()
    data[TXN].x = torch.from_numpy(x_local)
    data[TXN].y = torch.from_numpy(y)
    data[TXN].tid = torch.from_numpy(tx_ids)
    data[TXN].time_step = torch.from_numpy(time_steps)
    data[TXN].timestamp = torch.from_numpy(time_steps * 1_000_000)
    data[EDGE_TYPE].edge_index = edge_index
    data.feature_names = [f"local_{i}" for i in range(NUM_LOCAL_FEATURES)]
    return data


def _slice_by_steps(hetero: HeteroData, lo: int, hi: int) -> HeteroData:
    steps = hetero[TXN].time_step
    mask = (steps >= lo) & (steps <= hi)
    idx = torch.nonzero(mask, as_tuple=False).reshape(-1)

    remap = torch.full((hetero[TXN].num_nodes,), -1, dtype=torch.long)
    remap[idx] = torch.arange(idx.numel(), dtype=torch.long)

    out = HeteroData()
    out[TXN].x = hetero[TXN].x[idx].clone()
    out[TXN].y = hetero[TXN].y[idx].clone()
    out[TXN].time_step = hetero[TXN].time_step[idx].clone()
    out[TXN].timestamp = hetero[TXN].timestamp[idx].clone()
    if "tid" in hetero[TXN]:
        out[TXN].tid = hetero[TXN].tid[idx].clone()

    ei = hetero[EDGE_TYPE].edge_index
    src_m = remap[ei[0]]
    dst_m = remap[ei[1]]
    keep = (src_m >= 0) & (dst_m >= 0)
    out[EDGE_TYPE].edge_index = torch.stack([src_m[keep], dst_m[keep]], dim=0)
    if hasattr(hetero, "feature_names"):
        out.feature_names = list(hetero.feature_names)
    return out


def split_elliptic_temporal(
    hetero: HeteroData,
    train_steps: Tuple[int, int] = (1, 34),
    val_steps: Tuple[int, int] = (35, 40),
    test_steps: Tuple[int, int] = (41, 49),
) -> Tuple[HeteroData, HeteroData, HeteroData]:
    train_data = _slice_by_steps(hetero, train_steps[0], train_steps[1])
    val_data = _slice_by_steps(hetero, val_steps[0], val_steps[1])
    test_data = _slice_by_steps(hetero, test_steps[0], test_steps[1])
    return train_data, val_data, test_data


__all__ = ["load_elliptic_as_hetero", "split_elliptic_temporal"]
