"""Tests for src.eval.headroom.compute_headroom."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.eval.headroom import compute_headroom


def test_compute_headroom_mock_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "benchmark_results.csv"
    rows = [
        {"delay": "delay_low", "loss": "naive_bce", "oracle": False, "status": "ok", "test_pr_auc": 0.40},
        {"delay": "delay_low", "loss": "naive_bce", "oracle": False, "status": "ok", "test_pr_auc": 0.44},
        {"delay": "delay_low", "loss": "oracle", "oracle": True, "status": "ok", "test_pr_auc": 0.60},
        {"delay": "delay_low", "loss": "oracle", "oracle": True, "status": "ok", "test_pr_auc": 0.64},
        {"delay": "delay_high", "loss": "naive_bce", "oracle": False, "status": "ok", "test_pr_auc": 0.30},
        {"delay": "delay_high", "loss": "naive_bce", "oracle": True, "status": "ok", "test_pr_auc": 0.55},
        {"delay": "delay_high", "loss": "naive_bce", "oracle": False, "status": "failed", "test_pr_auc": 0.01},
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    res = compute_headroom(str(csv_path), ["delay_low", "delay_high", "delay_missing"], metric="test_pr_auc")

    assert res["delay_low"]["naive"] == pytest.approx(0.42)
    assert res["delay_low"]["oracle"] == pytest.approx(0.62)
    assert res["delay_low"]["headroom"] == pytest.approx(0.20)

    assert res["delay_high"]["naive"] == pytest.approx(0.30)
    assert res["delay_high"]["oracle"] == pytest.approx(0.55)
    assert res["delay_high"]["headroom"] == pytest.approx(0.25)

    assert math.isnan(res["delay_missing"]["naive"])
    assert math.isnan(res["delay_missing"]["oracle"])
    assert math.isnan(res["delay_missing"]["headroom"])
