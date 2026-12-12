"""Master Specification compliance tests: backbone fairness, prior estimation, warm-up, cost-sensitive scale, sweep_lambda."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml
from torch_geometric.data import HeteroData

from src.data.ieee_loader import SECONDS_PER_DAY
from src.graph.builder import PNU_CODES, TXN
from src.losses import calibration as calib_mod
from src.losses.baseline_pu import FNW, FSIW, nnPU
from src.losses.delay_ipw import DelayIPWLoss
from src.losses.tw_nndf import AgeAwarePULoss, HybridTWnnDFLoss
from src.models.classifier import FraudClassifier
from src.train.trainer import drop_immature_nodes

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_master_spec_configs_and_fairness():
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    bench = yaml.safe_load((REPO_ROOT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))["benchmark"]

    assert base["seeds"] == [42, 43, 44, 45, 46]
    assert base["sampler"]["batch_size"] == 1024
    assert base["sampler"]["strict_time"] is False
    assert base["features"]["lp_features"]["enabled"] is True

    m = base["model"]
    assert m["hidden_dim"] == 64
    assert m["num_layers"] == 2
    assert m["dropout"] == 0.2
    assert m["use_temporal"] is True

    t = base["train"]
    assert t["lr"] == 0.001
    assert t["epochs"] == 100
    assert t["patience"] == 10
    assert t["nnpu_warmup_epochs"] == 0

    # Both SAGE and GAT share the exact same FraudClassifier head & GRU temporal encoder
    vocab = {"card": 16}
    sage = FraudClassifier.from_config(m, in_dim=32, entity_vocab_sizes=vocab, conv_type="sage")
    gat = FraudClassifier.from_config(m, in_dim=32, entity_vocab_sizes=vocab, conv_type="gat")
    assert sage.backbone.use_temporal is True and hasattr(sage.backbone, "gru")
    assert gat.backbone.use_temporal is True and hasattr(gat.backbone, "gru")
    assert len(sage.head) == len(gat.head)

    # Benchmark groups enforce use_temporal=True and lp=True
    assert bench["seeds"] == [42, 43, 44, 45, 46]
    for gname in ("main_sage", "main_gat", "oracle_sage", "oracle_gat"):
        g = bench["groups"][gname]
        assert g["use_temporal"] is True
        assert g["lp"] is True

    # sweep_lambda group on Validation seed=42
    sw = bench["groups"]["sweep_lambda"]
    assert sw["seeds"] == [42]
    assert sw["val_only"] is True
    assert [v["lambda_pu"] for v in sw["variants"].values()] == [0.1, 0.5, 1.0, 2.0, 5.0]

    # RQF-03: baseline_external group
    ext = bench["groups"]["baseline_external"]
    assert ext["enabled"] is True
    assert ext["losses"] == ["nnpu", "fnw", "fsiw"]


def test_twnndf_cost_sensitive_mean_one_and_warmup():
    loss_fn = HybridTWnnDFLoss(
        prior=0.018, lambda_pu=1.0, amount_weighted=True, amount_ref=100.0, warmup_epochs=5,
        maturity_window_days=7.0,
    )
    amt = torch.tensor([10.0, 50.0, 200.0, 1000.0])
    w = loss_fn._row_weights(amt, 4, amt)
    assert torch.isclose(w.mean(), torch.tensor(1.0), atol=1e-5)

    pnu = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    y_obs = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.float32)
    age = torch.tensor([20.0, 20.0, 20.0, 20.0, 2.0, 3.0])
    amt6 = torch.tensor([10.0, 50.0, 20.0, 30.0, 100.0, 500.0])
    logits = torch.randn(6, requires_grad=True)

    # Epoch 1 (<= 5): Maturity-Masked BCE only (U gradient == 0)
    l1 = loss_fn(logits, y_obs, pnu, age_days=age, amount=amt6, current_epoch=1)
    l1.backward()
    assert torch.all(logits.grad[pnu == 2] == 0)

    # Epoch 6 (> 5): Full TW-nnDF with region-proportion scaling (U receives gradient)
    logits.grad.zero_()
    l6 = loss_fn(logits, y_obs, pnu, age_days=age, amount=amt6, current_epoch=6)
    l6.backward()
    assert torch.isfinite(l6)
    assert torch.any(logits.grad[pnu == 2] != 0)


def test_rqf02_shared_mature_lambda_estimator_and_no_prior_calib():
    assert not hasattr(calib_mod, "SlidingWindowPrior")
    assert not hasattr(calib_mod, "sliding_window_prior")

    w_days = 7.0
    age = torch.tensor([20.0, 18.0, 15.0, 12.0, 2.0, 1.0])
    y_obs = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    pnu = torch.tensor([0, 0, 0, 1, 0, 2], dtype=torch.long)
    # Immature positive has tiny delay 0.05d (must be ignored by mature-cohort estimator!)
    delay_days = torch.tensor([2.0, 3.0, 4.0, 5.0, 0.05, 1.0])

    aa = AgeAwarePULoss(lam=None, maturity_window_days=w_days, estimate_lambda_from_mature=True)
    ipw = DelayIPWLoss(lam=None, estimate_lambda_from_mature=True, maturity_window_days=w_days)

    lam_aa = aa.fit_lambda_from_mature(age, y_obs, delay_days=delay_days)
    lam_ipw = ipw.fit_lambda_from_mature(age, y_obs, delay_days=delay_days)
    assert lam_aa == pytest.approx(lam_ipw, rel=1e-9)
    assert math.isfinite(lam_aa) and 0.1 < lam_aa < 1.0


def test_rqf03_external_pu_baselines_forward_backward():
    pnu = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    y_obs = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    age = torch.tensor([20.0, 15.0, 18.0, 12.0, 2.0, 4.0])
    delay = torch.tensor([2.0, 3.0, 5.0, 4.0, 1.0, 2.0])

    for loss_fn in (
        nnPU(prior=0.2, gamma=0.5, beta=0.0),
        FNW(maturity_window_days=7.0, estimate_lambda_from_mature=True),
        FSIW(maturity_window_days=7.0, estimate_lambda_from_mature=True),
    ):
        logits = torch.randn(6, requires_grad=True)
        if isinstance(loss_fn, nnPU):
            loss = loss_fn(logits, y_obs, pnu, age_days=age)
        else:
            loss = loss_fn(logits, y_obs, pnu, age_days=age, delay_days=delay)
        loss.backward()
        assert torch.isfinite(loss)
        assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


def test_rqf04_drop_immature_nodes_remaps_graph():
    label_cut = 30.0 * SECONDS_PER_DAY
    data = HeteroData()
    data.label_cut = label_cut
    # Nodes 0, 1 are mature (age 20d, 10d >= 7d); nodes 2, 3 are immature (age 3d, 1d < 7d)
    times = torch.tensor([
        int((30 - 20) * SECONDS_PER_DAY),
        int((30 - 10) * SECONDS_PER_DAY),
        int((30 - 3) * SECONDS_PER_DAY),
        int((30 - 1) * SECONDS_PER_DAY),
    ], dtype=torch.long)
    data[TXN].x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    data[TXN].time = times
    data[TXN].pnu = torch.tensor([0, 1, 2, 2], dtype=torch.long)
    data[TXN].y_obs = torch.tensor([1, 0, 0, 0], dtype=torch.long)
    data[TXN].in_train_view = torch.ones(4, dtype=torch.bool)
    data[TXN].seed_mask = torch.ones(4, dtype=torch.bool)
    data[TXN].num_nodes = 4

    data["card"].node_id = torch.arange(2, dtype=torch.long)
    data["card"].time = torch.tensor([times[0], times[1]], dtype=torch.long)
    data["card"].num_nodes = 2

    ei = torch.tensor([[0, 1, 2, 3], [0, 1, 0, 1]], dtype=torch.long)
    data[(TXN, "uses_card", "card")].edge_index = ei
    data[(TXN, "uses_card", "card")].timestamp = times
    data[("card", "rev_uses_card", TXN)].edge_index = ei.flip(0).contiguous()
    data[("card", "rev_uses_card", TXN)].timestamp = times

    stats = drop_immature_nodes(data, window_days=7.0)
    assert stats == {"n_before": 4, "n_after": 2, "n_dropped": 2}
    assert data[TXN].num_nodes == 2
    assert data[TXN].x.shape == (2, 3)
    assert torch.equal(data[(TXN, "uses_card", "card")].edge_index, torch.tensor([[0, 1], [0, 1]]))
    assert torch.equal(data[("card", "rev_uses_card", TXN)].edge_index, torch.tensor([[0, 1], [0, 1]]))
