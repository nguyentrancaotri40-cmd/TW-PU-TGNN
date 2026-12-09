"""Master Specification compliance tests: backbone fairness, prior estimation, warm-up, cost-sensitive scale, sweep_lambda."""
from __future__ import annotations

from pathlib import Path

import torch
import yaml

from src.graph.builder import PNU_CODES
from src.losses.calibration import estimate_mature_cohort_prior
from src.losses.tw_nndf import HybridTWnnDFLoss
from src.models.classifier import FraudClassifier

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
    assert t["patience"] == 15
    assert t["nnpu_warmup_epochs"] == 5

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


def test_prior_estimation_delay_low_not_off_by_4x():
    torch.manual_seed(42)
    n = 10_000
    age = torch.cat([torch.linspace(7.0, 60.0, 7000), torch.linspace(0.0, 6.9, 3000)])
    y_true = (torch.rand(n) < 0.025).long()
    y_obs = y_true.clone()
    imm = age < 7.0
    y_obs[imm] = (y_true[imm].bool() & (torch.rand(int(imm.sum())) < 0.3)).long()
    pnu = torch.where(y_obs == 1, PNU_CODES["P"], torch.where(age >= 7.0, PNU_CODES["N"], PNU_CODES["U"]))

    pi_true = float(y_true[pnu == PNU_CODES["U"]].float().mean())
    pi_est = estimate_mature_cohort_prior(y_obs, pnu, age, 7.0, y_true=y_true)
    ratio = pi_est / max(pi_true, 1e-6)
    assert 0.5 <= ratio <= 2.0, f"pi_est={pi_est:.4f} drifted too far from pi_true={pi_true:.4f}"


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
