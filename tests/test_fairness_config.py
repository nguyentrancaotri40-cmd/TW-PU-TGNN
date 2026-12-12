"""Fairness configuration tests: uniform LR, patience=10, nnpu_warmup_epochs=0, and epoch-1 checkpointing."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.train.trainer import LOSS_NAMES, TrainConfig
from src.train.utils import EarlyStopper, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_base_config_fairness_lr_and_patience() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    assert float(cfg["train"]["lr"]) == pytest.approx(1e-3)
    assert int(cfg["train"]["patience"]) == 10
    assert int(cfg["train"]["nnpu_warmup_epochs"]) == 0

    for loss_name in LOSS_NAMES:
        tcfg = TrainConfig.from_cfg(cfg, loss=loss_name)
        assert tcfg.lr == pytest.approx(1e-3)
        assert tcfg.patience == 10
        assert tcfg.nnpu_warmup_epochs == 0

    oracle_cfg = TrainConfig.from_cfg(cfg, loss="naive_bce", oracle=True)
    assert oracle_cfg.lr == pytest.approx(1e-3)
    assert oracle_cfg.patience == 10


def test_no_post_warmup_lr_scale_in_trainer() -> None:
    trainer_src = (REPO_ROOT / "src" / "train" / "trainer.py").read_text(encoding="utf-8")
    assert "post_warmup_scale" not in trainer_src


def test_early_stopper_checkpoints_from_epoch_one() -> None:
    stopper = EarlyStopper(patience=10, min_delta=0.0, start_epoch=1, ignore_before_start=False)
    assert stopper.update(0.50, epoch=1) is True
    assert stopper.best_epoch == 1
    assert stopper.update(0.45, epoch=2) is False
    assert stopper.best_epoch == 1
    assert stopper.bad_epochs == 1


def test_base_config_estimates_lambda_from_mature() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
    assert cfg["loss"]["tw_nndf"]["estimate_lambda_from_mature"] is True
    assert cfg["loss"]["delay_ipw"]["estimate_lambda_from_mature"] is True


def test_ablation_keep_nodes_validation() -> None:
    assert TrainConfig().ablation_keep_nodes == "keep"
    assert TrainConfig(ablation_keep_nodes="drop").ablation_keep_nodes == "drop"
    with pytest.raises(ValueError, match="ablation_keep_nodes"):
        TrainConfig(ablation_keep_nodes="invalid")
