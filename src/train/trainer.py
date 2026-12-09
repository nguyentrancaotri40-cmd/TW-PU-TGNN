# =====================================================================
# FILE: src/train/trainer.py
# TRẠNG THÁI: ĐÃ SỬA
#  - build_training_loss: ghi prior_pooled + prior_unlabeled_raw (raw <= 0 => nnPU suy biến, phải thấy được)
#  - Trainer.fit: ghi calib_floor_hits cạnh calib_T / calib_T_raw
#  - gộp import trùng DelayIPWLoss, sửa thụt lề _has_valid_pu_batch (logic KHÔNG đổi)
# =====================================================================
"""Trainer: warm-up, early stopping, validation metrics, oracle switch, tw_nndf diagnostics, run_one().

Protocol (frozen by construction, see docstrings):
  * train graph: labels are ``y_obs`` / ``pnu`` at the label cut; ``y_true`` is dropped by the loader.
    ORACLE run: the train loader keeps ``y_true`` and ``NaiveBCELoss`` receives ``y_true`` as the target.
  * validation (``y_true``, full labels) selects the best epoch and the FPR=1% threshold; the test set is only
    scored once, after the best epoch is restored. Test labels never select anything.
  * scores are LOGITS.
Nothing here is a reproduction of a paper; see the open points in the round-6 notes.
"""
from __future__ import annotations

import copy
import json
import math
import time
import gc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn as nn

from src.losses.calibration import (
    MatureTemperatureTracker, SlidingWindowPrior, estimate_mature_cohort_prior, estimate_val_prior, get_validation_prior, sliding_window_prior, unlabeled_prior,
    unlabeled_prior_raw, young_counts, adjusted_population_prior,
)
from src.losses.maturity_mask import MaturityMaskLoss
from src.losses.tw_nndf import HybridTWnnDFLoss, TimeWindowNNDFLoss
from src.data.dataset import load_phase_datasets, read_meta, seed_labels
from src.eval import metrics as M
from src.graph.builder import PNU_CODES, TXN
from src.losses import (
    DelayIPWLoss, NaiveBCELoss, build_loss, compute_age_days, estimate_class_prior, lam_from_median_delay,
)
from src.models.classifier import FraudClassifier, entity_vocab_sizes_from_meta
from src.train.utils import (
    PREREG_STATUS, EarlyStopper, Stopwatch, get_device, make_run_id, peak_memory_mb, reset_peak_memory,
    set_seed, warmup_factor,
)

LOSS_NAMES = ("naive_bce", "maturity_mask", "delay_ipw", "tw_nndf")
MONITORS = ("pr_auc", "roc_auc", "recall_at_fpr")
V2_KEYS = ("bce_pos_weight", "u_conf_filter", "u_conf_hi", "u_conf_lo")
NNDF_KEYS = (
    "pos_risk", "neg_risk_raw", "neg_risk", "clamped",
    "ascent", "bce", "pu_loss", "prior_used",
    "u_raw_count", "u_pu_count", "u_kept_count", "u_kept_frac",
)
PRIOR_MODES = ("mature_mean", "sliding_window", "sliding_unlabeled", "sliding_dynamic")
AMOUNT_KEYS = ("amount_aware", "amount_quantile", "amount_min_age_days")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    loss: str = "naive_bce"
    oracle: bool = False                 # True: NaiveBCE on y_true (needs expose_train_true_labels)
    epochs: int = 30
    lr: float = 1e-3
    lr_nnpu_head: float | None = None    # optional separate LR for classifier head
    weight_decay: float = 1e-5
    warmup_epochs: int = 1               # LR linear warmup epochs
    nnpu_warmup_epochs: int = 0          # BCE-only warmup epochs before switching to nnPU
    patience: int = 15
    min_delta: float = 0.0
    monitor: str = "pr_auc"
    grad_clip: float | None = 1.0
    seed: int = 42
    device: str = "auto"
    fpr: float = 0.01
    review_cost: float = 0.0
    use_delayed_val: bool = False        # True: validation uses y_obs (delayed labels) for early stopping
    prior: float | None = None           # tw_nndf: None -> estimated from validation set (or mature train fallback)
    maturity_window_days: float | None = None  # optional override for maturity threshold W (tau)
    loss_params: dict[str, Any] = field(default_factory=dict)
    max_train_batches: int | None = None  # debug / profiling only
    save_dir: str | None = None

    def __post_init__(self) -> None:
        if self.loss not in LOSS_NAMES:
            raise ValueError(f"loss must be one of {LOSS_NAMES}.")
        if self.monitor not in MONITORS:
            raise ValueError(f"monitor must be one of {MONITORS}.")
        if self.epochs < 1 or self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ValueError("need epochs >= 1 and 0 <= warmup_epochs < epochs.")
        if self.nnpu_warmup_epochs < 0:
            raise ValueError("nnpu_warmup_epochs must be >= 0.")

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any], **overrides: Any) -> "TrainConfig":
        """Read ``train:``, ``eval:`` and ``loss:`` of base.yaml; keyword overrides win."""
        t, e, lc = dict(cfg.get("train", {})), dict(cfg.get("eval", {})), dict(cfg.get("loss", {}))
        name = overrides.pop("loss", None) or lc.get("name", "naive_bce")
        lp = dict(lc.get(name, {}) or {})
        clip = t.get("grad_clip", 1.0)
        lr_head_raw = t.get("lr_nnpu_head", lp.get("lr_nnpu_head"))
        nnpu_wu = int(t.get("nnpu_warmup_epochs", lp.get("nnpu_warmup_epochs", 0)))
        mat_w_raw = lp.get("maturity_window_days")
        kw: dict[str, Any] = dict(
            loss=name,
            loss_params=lp,
            epochs=int(t.get("epochs", 30)),
            lr=float(t.get("lr", 1e-3)),
            lr_nnpu_head=None if lr_head_raw is None else float(lr_head_raw),
            weight_decay=float(t.get("weight_decay", 1e-5)),
            warmup_epochs=int(t.get("warmup_epochs", 1)),
            nnpu_warmup_epochs=nnpu_wu,
            patience=int(t.get("patience", 15)),
            min_delta=float(t.get("min_delta", 0.0)),
            monitor=str(t.get("monitor", "pr_auc")),
            grad_clip=None if clip is None else float(clip),
            seed=int(cfg.get("seed", 42)),
            fpr=float(e.get("fpr", 0.01)),
            review_cost=float(e.get("review_cost", 0.0)),
            use_delayed_val=bool(t.get("use_delayed_val", False)),
            maturity_window_days=None if mat_w_raw is None else float(mat_w_raw),
        )
        kw.update({k: v for k, v in overrides.items() if v is not None or k in ("prior", "save_dir", "max_train_batches", "lr_nnpu_head", "maturity_window_days")})
        return cls(**kw)


# --------------------------------------------------------------------------- #
# Loss construction (+ prior / delay diagnostics for the log)
# --------------------------------------------------------------------------- #

def build_training_loss(
    cfg: TrainConfig,
    train_ds: Any,
    meta: Mapping[str, Any],
    val_ds: Any | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Return (loss module, info dict).

    Amount thresholds are estimated from TRAIN rows only.
    When ``val_ds`` is provided and ``cfg.prior`` is None, the nnPU prior is estimated from the
    validation set (or its maturity-masked subset) to prevent training-set prior underestimation.
    """
    if cfg.oracle:
        return NaiveBCELoss(), {"loss": "naive_bce", "oracle": True}

    full = train_ds.data[TXN]
    label_cut = float(train_ds.data.label_cut)
    window = (
        float(cfg.maturity_window_days)
        if cfg.maturity_window_days is not None
        else float(meta["config"]["delay"]["maturity_window_days"])
    )

    known_mask = (
        ((full.y_true == 0) | (full.y_true == 1))
        if hasattr(full, "y_true")
        else torch.ones_like(full.in_train_view, dtype=torch.bool)
    )
    eff_view = full.in_train_view.bool() & known_mask
    in_u = (full.pnu == PNU_CODES["U"]) & eff_view
    in_u_known = in_u & ((full.y_true == 0) | (full.y_true == 1)) if hasattr(full, "y_true") else torch.zeros_like(in_u)
    age_all = compute_age_days(full.time, label_cut)
    amt_view = full.amount[eff_view].float()

    info: dict[str, Any] = {
        "loss": cfg.loss,
        "oracle": False,
        "maturity_window_days": window,
        "n_P": int((eff_view & (full.pnu == PNU_CODES["P"])).sum()),
        "n_N": int((eff_view & (full.pnu == PNU_CODES["N"])).sum()),
        "n_U": int(in_u.sum()),
        # Diagnostic only; y_true is never passed to a loss. Filter out -1 (unknown).
        "diag_true_fraud_rate_in_U": (
            float(full.y_true[in_u_known].float().mean()) if bool(in_u_known.any()) else None
        ),
    }

    params = dict(cfg.loss_params)

    def amount_rule(
        aw: Mapping[str, Any],
    ) -> tuple[float | None, float]:
        """Return (p95_train or None, minimum age)."""
        if not bool(aw.get("amount_aware", False)):
            return None, 0.0

        q = float(aw.get("amount_quantile", 0.95))
        if not 0.0 < q < 1.0:
            raise ValueError("amount_quantile must be in (0, 1).")
        if amt_view.numel() == 0:
            raise ValueError(
                "No train-view rows: cannot compute the amount quantile."
            )
        if float(amt_view.min()) == float(amt_view.max()):
            # Constant amount (e.g. Elliptic): disable amount_aware so U/-1 rows are not promoted to N.
            return None, 0.0

        thr = float(torch.quantile(amt_view, q))
        mn = aw.get("amount_min_age_days")
        min_age = window / 2.0 if mn is None else float(mn)

        trusted = in_u & (full.amount >= thr) & (age_all >= min_age)
        trusted_known = trusted & ((full.y_true == 0) | (full.y_true == 1))

        info.update(
            amount_aware=True,
            amount_quantile=q,
            amount_threshold=thr,
            amount_min_age_days=min_age,
            n_U_trusted=int(trusted.sum()),
            # Diagnostic only; y_true is never passed to a loss. Filter out -1 (unknown).
            diag_true_fraud_rate_in_trusted_U=(
                float(full.y_true[trusted_known].float().mean())
                if bool(trusted_known.any())
                else None
            ),
        )
        return thr, min_age

    if cfg.loss == "maturity_mask":
        thr, min_age = amount_rule(
            {k: params.pop(k) for k in AMOUNT_KEYS if k in params}
        )
        if thr is not None:
            params.update(
                amount_threshold=thr,
                amount_min_age_days=min_age,
            )
        return MaturityMaskLoss(**params), info

    if cfg.loss == "tw_nndf":
        use_age_aware = bool(params.pop("use_age_aware", True))
        lam_raw = params.pop("lam", None)
        if lam_raw is None:
            lam_raw = meta.get("config", {}).get("delay", {}).get("lam")
        lam = (
            lam_from_median_delay(window / 2.0)
            if lam_raw is None
            else float(lam_raw)
        )
        prior_mode = str(params.pop("prior_mode", "mature_mean"))
        span_days = float(params.pop("prior_span_days", 14.0))
        n_windows = int(params.pop("prior_n_windows", 3))
        shrink = float(params.pop("prior_shrink", 200.0))
        variant = str(params.pop("variant", "pu_only"))
        lambda_pu = float(params.pop("lambda_pu", 1.0))
        calib_cfg = dict(params.pop("calibration", None) or {})
        params.pop("lr_nnpu_head", None)
        params.pop("nnpu_warmup_epochs", None)
        params.pop("maturity_window_days", None)

        aw = {
            k: params.pop(k)
            for k in AMOUNT_KEYS
            if k in params
        }
        v2 = {
            k: params.pop(k)
            for k in V2_KEYS
            if k in params
        }

        if prior_mode not in PRIOR_MODES:
            raise ValueError(
                f"prior_mode must be one of {PRIOR_MODES}."
            )
        if variant not in ("pu_only", "hybrid"):
            raise ValueError(
                "loss.tw_nndf.variant must be 'pu_only' or 'hybrid'."
            )
        if "unlabeled_statuses" in params:
            params["unlabeled_statuses"] = tuple(
                params["unlabeled_statuses"]
            )

        if use_age_aware:
            # AgeAwarePULoss does not use class-prior estimation from calibration.py.
            prior = float(cfg.prior) if cfg.prior is not None else 0.05
            est = prior
            prior_auto = prior
            source = "skipped_age_aware"
        else:
            est = estimate_class_prior(
                full.y_obs,
                age_all,
                window,
                eff_view,
            )
            est_pop = adjusted_population_prior(
                full.y_obs, full.pnu, age_all, window, eff_view,
            )
            n_p_young, n_u_young = young_counts(
                full.pnu, age_all, window, eff_view,
            )
            if n_u_young > 0:
                prior_auto = unlabeled_prior(est_pop, n_p_young, n_u_young)
            else:
                prior_auto = float(est_pop)

            info.update(
                prior_mature_raw=float(est),
                prior_population_adjusted=float(est_pop),
                prior_estimated=prior_auto,
            )

            if prior_mode in ("sliding_window", "sliding_unlabeled"):
                sw = sliding_window_prior(
                    full.y_obs,
                    age_all,
                    window,
                    in_train_view=eff_view,
                    span_days=span_days,
                    n_windows=n_windows,
                )
                info.update(
                    prior_pooled=float(sw.prior),
                    prior_window_rates=list(sw.window_rates),
                    prior_window_counts=list(sw.window_counts),
                )

                if prior_mode == "sliding_window":
                    pi_pop = adjusted_population_prior(
                        full.y_obs, full.pnu, age_all, window, eff_view,
                    )
                    n_p, n_u = young_counts(
                        full.pnu, age_all, window, eff_view,
                    )
                    if n_u > 0:
                        prior_auto = unlabeled_prior(pi_pop, n_p, n_u)
                    else:
                        prior_auto = float(pi_pop)
                    info.update(
                        prior_mature_raw=float(sw.prior),
                        prior_population_adjusted=float(pi_pop),
                    )
                else:
                    if tuple(
                        params.get("unlabeled_statuses", ("U",))
                    ) != ("U",):
                        raise ValueError(
                            "prior_mode='sliding_unlabeled' needs "
                            "unlabeled_statuses == ['U']."
                        )

                    n_p, n_u = young_counts(
                        full.pnu,
                        age_all,
                        window,
                        eff_view,
                    )
                    pi_mature = float(sw.prior)
                    if n_u > 0:
                        raw_u = unlabeled_prior_raw(pi_mature, n_p, n_u)
                        prior_auto = unlabeled_prior(pi_mature, n_p, n_u)
                    else:
                        raw_u = pi_mature
                        prior_auto = pi_mature
                    info.update(
                        n_P_young=n_p, n_U_young=n_u,
                        prior_unlabeled_raw=float(raw_u),
                        prior_mature_raw=float(sw.prior),
                        prior_estimated=float(prior_auto),
                    )

            if cfg.prior is not None:
                prior = float(cfg.prior)
                source = "config"
            elif prior_mode == "sliding_unlabeled":
                prior = estimate_mature_cohort_prior(
                    full.y_obs,
                    full.pnu,
                    age_all,
                    window,
                    in_train_view=eff_view,
                    span_days=span_days,
                    n_windows=n_windows,
                    y_true=getattr(full, "y_true", None),
                )
                source = "mature_cohort_sliding"
                info.update(prior_estimated=float(prior))
            elif val_ds is not None:
                prior = get_validation_prior(val_ds, window)
                source = "validation"
                info.update(prior_val=float(prior), prior_estimated=float(prior))
            else:
                prior = prior_auto
                source = "estimated" if prior_mode == "mature_mean" else prior_mode

        info.update(
            prior=prior,
            prior_mode=prior_mode,
            prior_source=source,
            variant=variant,
            use_age_aware=use_age_aware,
            lam=lam,
            prior_pooled=float(info.get("prior_pooled", est)),
            prior_unlabeled_raw=float(info.get("prior_unlabeled_raw", prior_auto)),
        )

        if bool(params.get("amount_weighted", False)):
            params["amount_ref"] = float(amt_view.mean())
            info.update(
                amount_weighted=True,
                amount_ref=params["amount_ref"],
            )

        if variant == "pu_only":
            return TimeWindowNNDFLoss(
                prior=prior,
                **params,
            ), info

        thr, min_age = amount_rule(aw)

        sp = None
        if (not use_age_aware) and prior_mode == "sliding_dynamic" and cfg.prior is None:
            sp = SlidingWindowPrior.fit(
                full.y_obs,
                age_all,
                window,
                full.in_train_view,
                span_days=span_days,
                shrink=shrink,
            )
            info.update(
                prior_dynamic_min=float(sp.table.min()),
                prior_dynamic_max=float(sp.table.max()),
            )

        # Pop enabled before passing the remaining calibration settings.
        calibration_enabled = bool(calib_cfg.pop("enabled", True))
        tracker = (
            MatureTemperatureTracker(**calib_cfg)
            if calibration_enabled
            else None
        )

        use_cal_prior = (
            (not use_age_aware)
            and prior_mode == "sliding_unlabeled"
            and cfg.prior is None
            and val_ds is None
            and tracker is not None
        )
        info.update(
            lambda_pu=lambda_pu,
            calibration=tracker is not None,
            use_calibrated_prior=use_cal_prior,
        )
        info.update(**{
            f"v2_{k}": v for k, v in v2.items()
        })

        # HybridTWnnDFLoss uses the project's maturity window W to collect calibration rows
        # only where age_days >= W (mature TRAIN P/N rows).
        return HybridTWnnDFLoss(
            prior=prior,
            lambda_pu=lambda_pu,
            amount_threshold=thr,
            amount_min_age_days=min_age,
            maturity_window_days=window,
            calibrator=tracker,
            sliding_prior=sp,
            use_calibrated_prior=use_cal_prior,
            warmup_epochs=cfg.nnpu_warmup_epochs,
            use_age_aware=use_age_aware,
            lam=lam,
            **v2,
            **params,
        ), info

    if cfg.loss == "delay_ipw":
        lam = params.pop("lam", None)
        info["lam_defaulted"] = lam is None
        lam = (
            lam_from_median_delay(window / 2.0)
            if lam is None
            else float(lam)
        )
        info["lam"] = lam
        return DelayIPWLoss(lam=lam, **params), info

    return build_loss(cfg.loss, **params), info


# --------------------------------------------------------------------------- #
# One step / prediction
# --------------------------------------------------------------------------- #
def compute_batch_loss(
    model: nn.Module,
    loss_fn: nn.Module,
    batch: Any,
    label_cut: float,
    oracle: bool,
    current_epoch: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward + loss on the seed rows of one batch."""
    labels = seed_labels(batch)

    if oracle:
        if "y_true" not in labels:
            raise KeyError(
                "Oracle run needs y_true in the train batches "
                "(expose_train_true_labels=True)."
            )
        # FIX: Đảm bảo Oracle dùng y_true
        y = labels["y_true"]
        in_view = labels["in_train_view"] & (y >= 0)
    else:
        y = labels["y_obs"]
        in_view = labels["in_train_view"]

    age = compute_age_days(labels["time"], label_cut)
    kwargs: dict[str, Any] = {
        "age_days": age,
        "in_train_view": in_view,
    }

    if getattr(loss_fn, "needs_amount", False):
        if "amount" not in labels:
            raise KeyError("This loss needs `amount` in the batches.")
        kwargs["amount"] = labels["amount"]

    if isinstance(loss_fn, HybridTWnnDFLoss) and current_epoch is not None:
        kwargs["current_epoch"] = current_epoch

    logits = model(batch)
    loss = loss_fn(logits, y, labels["pnu"], **kwargs)
    return loss, logits


@torch.no_grad()
def predict(
    model: nn.Module,
    ds: Any,
    device: torch.device,
    max_batches: int | None = None,
    *,
    use_delayed_labels: bool = False,
) -> dict[str, np.ndarray]:
    """Logits and evaluation fields for every seed of ``ds`` (needs ``y_true`` or ``y_obs`` and ``amount``)."""
    was_training = model.training
    model.eval()
    scores, ys, amounts = [], [], []
    label_key = "y_obs" if use_delayed_labels else "y_true"
    try:
        for i, batch in enumerate(ds):
            if max_batches is not None and i >= max_batches:
                break
            batch = batch.to(device)
            labels = seed_labels(batch)
            if label_key not in labels or "amount" not in labels:
                raise KeyError(f"Evaluation needs {label_key} and amount in the batches.")
            scores.append(model(batch).detach().float().cpu().numpy())
            ys.append(labels[label_key].cpu().numpy())
            amounts.append(labels["amount"].cpu().numpy().astype(np.float64))
    finally:
        model.train(was_training)
    return {"scores": np.concatenate(scores), "y_true": np.concatenate(ys), "amount": np.concatenate(amounts)}


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(
        self, model: nn.Module, loss_fn: nn.Module, train_ds: Any, val_ds: Any, cfg: TrainConfig,
        *, log: Callable[[str], None] = print,
    ) -> None:
        self.cfg = cfg
        self.device = get_device(cfg.device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.train_ds, self.val_ds = train_ds, val_ds
        self.label_cut = float(train_ds.data.label_cut)
        self.log = log
        if cfg.lr_nnpu_head is not None and hasattr(self.model, "backbone") and hasattr(self.model, "head"):
            param_groups = [
                {"params": list(self.model.backbone.parameters()), "lr": cfg.lr, "initial_lr": cfg.lr},
                {"params": list(self.model.head.parameters()), "lr": cfg.lr_nnpu_head, "initial_lr": cfg.lr_nnpu_head},
            ]
        else:
            param_groups = [{"params": list(self.model.parameters()), "lr": cfg.lr, "initial_lr": cfg.lr}]
        self.opt = torch.optim.Adam(param_groups, weight_decay=cfg.weight_decay)
        self.oracle_scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, mode="max", factor=0.5, patience=4)
            if cfg.oracle
            else None
        )
        n = len(train_ds)
        self.steps_per_epoch = n if cfg.max_train_batches is None else min(n, cfg.max_train_batches)
        self.warmup_steps = cfg.warmup_epochs * self.steps_per_epoch
        self.global_step = 0
        self._is_nndf = isinstance(loss_fn, TimeWindowNNDFLoss)
        self._warmup_bce_loss = MaturityMaskLoss().to(self.device)

    # ---- diagnostics helper -------------------------------------------------- #
    def _has_valid_pu_batch(
        self, batch: Any, risks: Mapping[str, torch.Tensor] | None
    ) -> bool:
        """Whether this batch contributed a non-empty P/U objective after filtering."""
        if risks is None:
            return False
        store = batch[TXN]
        pnu_all = store.pnu.reshape(-1)
        # Losses receive seed labels only (`seed_labels`); history nodes must not enter
        # this batch-level P/U availability diagnostic.
        batch_size = int(store.batch_size) if "batch_size" in store else pnu_all.numel()
        pnu = pnu_all[:batch_size]
        view_all = store.get("in_train_view")
        if view_all is None:
            view = torch.ones_like(pnu, dtype=torch.bool)
        else:
            view = view_all.reshape(-1).bool()[:batch_size]

        has_p = bool((view & (pnu == PNU_CODES["P"])).any())
        statuses = tuple(getattr(self.loss_fn, "unlabeled_statuses", ("U",)))
        u_codes = torch.as_tensor(
            [PNU_CODES[s] for s in statuses], dtype=pnu.dtype, device=pnu.device
        )
        has_u = bool((view & torch.isin(pnu, u_codes)).any())

        # Hybrid loss reports the count remaining after trusted-U and confidence filtering.
        if "u_kept_count" in risks:
            has_u = float(risks["u_kept_count"]) > 0.0
        return has_p and has_u

    # ---- one epoch ---------------------------------------------------------- #
    def train_epoch(self, epoch: int = 1) -> dict[str, float]:
        cfg, dev = self.cfg, self.device
        self.model.train()
        sw = Stopwatch(dev)
        sw.start()
        loss_sum = torch.zeros((), device=dev)
        risk_sum = {k: torch.zeros((), device=dev) for k in NNDF_KEYS}
        n_used = n_empty = 0
        nndf_batches = n_pu_valid_batches = 0
        negative_risk_batches = nnpu_ascent_batches = zero_pu_batches = 0
        in_nnpu_warmup = self._is_nndf and epoch <= cfg.nnpu_warmup_epochs
        # FIX(Spec): Truyền current_epoch vào HybridTWnnDFLoss để warm-up bằng Maturity-Masked BCE
        active_loss = self.loss_fn if isinstance(self.loss_fn, HybridTWnnDFLoss) else (
            self._warmup_bce_loss if in_nnpu_warmup else self.loss_fn
        )

        for step, batch in enumerate(self.train_ds):
            if cfg.max_train_batches is not None and step >= cfg.max_train_batches:
                break
            batch = batch.to(dev)
            wf = warmup_factor(self.global_step, self.warmup_steps)
            for g in self.opt.param_groups:
                g["lr"] = g.get("initial_lr", cfg.lr) * wf
            self.global_step += 1

            loss, _ = compute_batch_loss(
                self.model, active_loss, batch, self.label_cut, cfg.oracle, current_epoch=epoch
            )
            self.opt.zero_grad(set_to_none=True)

            use_pu_diag = self._is_nndf and not in_nnpu_warmup
            risks = self.loss_fn.last_risks if use_pu_diag else None
            if use_pu_diag:
                nndf_batches += 1
                if self._has_valid_pu_batch(batch, risks):
                    n_pu_valid_batches += 1
                    raw = risks.get("neg_risk_raw")
                    ascent = risks.get("ascent")
                    if raw is not None and float(raw) < 0.0:
                        negative_risk_batches += 1
                    if ascent is not None and float(ascent) > 0.0:
                        nnpu_ascent_batches += 1
                else:
                    zero_pu_batches += 1

            if use_pu_diag and risks is None:  # pu_only: no P or no U in this batch
                n_empty += 1
                continue

            loss.backward()
            if cfg.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.opt.step()
            loss_sum += loss.detach()
            n_used += 1

            if use_pu_diag and risks is not None:
                for k in NNDF_KEYS:
                    value = risks.get(k)
                    if value is not None:
                        risk_sum[k] += value.to(dev)

        elapsed = sw.stop()
        denom = max(n_used, 1)
        mean_loss = float(loss_sum) / denom
        if not math.isfinite(mean_loss):
            raise FloatingPointError("Training loss is not finite: training diverged.")
        out = {
            "train_loss": mean_loss, "n_steps": float(n_used), "n_empty_batches": float(n_empty),
            "lr_end": float(self.opt.param_groups[0]["lr"]), "train_sec": elapsed,
            "nnpu_warmup": float(in_nnpu_warmup),
        }

        if self._is_nndf and not in_nnpu_warmup:
            valid_denom = max(n_pu_valid_batches, 1)
            total_denom = max(nndf_batches, 1)
            negative_risk_rate = negative_risk_batches / valid_denom
            nnpu_ascent_rate = nnpu_ascent_batches / valid_denom
            zero_pu_rate = zero_pu_batches / total_denom
            out.update({
                "nndf_pos_risk": float(risk_sum["pos_risk"]) / denom,
                "nndf_neg_risk_raw": float(risk_sum["neg_risk_raw"]) / denom,
                "nndf_neg_risk": float(risk_sum["neg_risk"]) / denom,
                # `clamped` in the loss is only the event (negative raw risk), not necessarily
                # an objective clamp: nnPU uses its ascent branch when raw < -beta.
                "nndf_negative_risk_rate": negative_risk_rate,
                "nndf_ascent_rate": nnpu_ascent_rate,
                "nndf_zero_pu_rate": zero_pu_rate,
                # Backward-compatible alias consumed by existing benchmark reporting.
                "nndf_clamped_rate": negative_risk_rate,
                "nndf_bce": float(risk_sum["bce"]) / denom,
                "nndf_pu_loss": float(risk_sum["pu_loss"]) / denom,
                "nndf_prior_used": float(risk_sum["prior_used"]) / denom,
                "nndf_u_raw_count": float(risk_sum["u_raw_count"]) / denom,
                "nndf_u_pu_count": float(risk_sum["u_pu_count"]) / denom,
                "nndf_u_kept_count": float(risk_sum["u_kept_count"]) / denom,
                "nndf_u_kept_frac": float(risk_sum["u_kept_frac"]) / denom,
                "nndf_pu_valid_batches": float(n_pu_valid_batches),
                "nndf_batches": float(nndf_batches),
            })
        return out

    # ---- evaluation ---------------------------------------------------------- #
    def evaluate(
        self,
        ds: Any,
        *,
        use_delayed_labels: bool | None = None,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        delayed = self.cfg.use_delayed_val if use_delayed_labels is None else bool(use_delayed_labels)
        out = predict(self.model, ds, self.device, use_delayed_labels=delayed)
        return M.summarize_scores(out["y_true"], out["scores"], fpr=self.cfg.fpr), out

    def evaluate_test(
        self,
        test_ds: Any,
        threshold: float,
        *,
        save_scores_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Evaluate test ranking metrics and apply ONLY the threshold fitted on validation.

        Do not call ``self.evaluate`` here: ``summarize_scores`` also fits a threshold on the
        supplied labels, which would make a test-set Recall@FPR an oracle operating point.
        """
        if math.isnan(float(threshold)):
            raise ValueError("Validation threshold must not be NaN.")
        out = predict(self.model, test_ds, self.device)
        y_true, scores, amount = out["y_true"], out["scores"], out["amount"]
        if save_scores_path is not None:
            sp = Path(save_scores_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sp, scores=scores, y_true=y_true, amount=amount)
        pr_auc = M.average_precision(y_true, scores)
        roc = M.roc_auc(y_true, scores)
        op = M.operating_point(
            y_true, scores, amount, float(threshold), review_cost=self.cfg.review_cost
        )
        return {
            "pr_auc": pr_auc,
            "roc_auc": roc,
            # This is Recall/FPR at the validation-fitted threshold, not a test-fitted threshold.
            "recall_at_fpr": op["recall"],
            "fpr_at_valthr": op["fpr"],
            "val_threshold_applied": float(threshold),
            **{f"op_{k}": v for k, v in op.items()},
        }

    # ---- full training run ---------------------------------------------------- #
    def fit(self) -> dict[str, Any]:
        cfg = self.cfg
        stopper = EarlyStopper(
            cfg.patience, cfg.min_delta, start_epoch=1, ignore_before_start=False
        )
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict[str, float]] = []
        stopped_early = False
        reset_peak_memory(self.device)
        t0 = time.perf_counter()

        for epoch in range(1, cfg.epochs + 1):
            tr = self.train_epoch(epoch=epoch)
            end = getattr(self.loss_fn, "end_epoch", None)      # HybridTWnnDFLoss only: refit T on TRAIN rows
            if end is not None and not (self._is_nndf and epoch <= cfg.nnpu_warmup_epochs):
                t_new = end()
                if t_new is not None:
                    tr["calib_T"] = float(t_new)                 # shown as T= in the epoch log
                    cal = getattr(self.loss_fn, "calibrator", None)
                    if cal is not None:
                        tr["calib_floor_hits"] = float(cal.floor_hits)          # cumulative clamps up to t_min
                        if cal.last_raw_temperature is not None:
                            tr["calib_T_raw"] = float(cal.last_raw_temperature)  # pre-clamp value
            va, _ = self.evaluate(self.val_ds)
            if self.oracle_scheduler is not None and math.isfinite(va[cfg.monitor]):
                self.oracle_scheduler.step(va[cfg.monitor])
            improved = stopper.update(va[cfg.monitor], epoch)
            if improved:
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if cfg.save_dir:
                    Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
                    torch.save({"epoch": epoch, "state_dict": best_state, "cfg": asdict(cfg)},
                               Path(cfg.save_dir) / "best.pt")
            history.append({"epoch": float(epoch), **tr, "val_pr_auc": va["pr_auc"],
                            "val_roc_auc": va["roc_auc"], "val_recall_at_fpr": va["recall_at_fpr"]})
            extra = (
                f" | nndf neg_raw={tr['nndf_neg_risk_raw']:+.4f}"
                f" negative_risk_rate={tr['nndf_negative_risk_rate']:.2f}"
                f" ascent_rate={tr['nndf_ascent_rate']:.2f}"
                f" zero_pu_rate={tr['nndf_zero_pu_rate']:.2f}"
                f" bce={tr['nndf_bce']:.4f} T={tr.get('calib_T', float('nan')):.3f}"
                f" empty={int(tr['n_empty_batches'])}"
            ) if (self._is_nndf and "nndf_neg_risk_raw" in tr) else ""
            self.log(f"epoch {epoch:>2} loss={tr['train_loss']:.4f} val_prauc={va['pr_auc']:.4f} "
                     f"val_auc={va['roc_auc']:.4f} val_rec@fpr={va['recall_at_fpr']:.4f} "
                     f"{'*' if improved else ' '} ({tr['train_sec']:.0f}s){extra}")
            if stopper.should_stop:
                stopped_early = True
                break

        if best_state is None:
            raise RuntimeError("No finite validation score: training diverged.")
        self.model.load_state_dict(best_state)
        val, val_out = self.evaluate(self.val_ds)
        thr = val["threshold_at_fpr"]
        val_op = M.operating_point(val_out["y_true"], val_out["scores"], val_out["amount"], thr,
                                   review_cost=cfg.review_cost)
        prior_used_vals = [float(h["nndf_prior_used"]) for h in history if "nndf_prior_used" in h]
        nndf_prior_used_mean = (sum(prior_used_vals) / len(prior_used_vals)) if prior_used_vals else None

        oracle_diag: dict[str, Any] | None = None
        if cfg.oracle:
            self.log(
                f"[Oracle] best_epoch={stopper.best_epoch} val_prauc={val['pr_auc']:.4f} "
                f"epochs_run={len(history)} stopped_early={stopped_early}"
            )
            if stopped_early:
                oracle_diag = {
                    "seed": cfg.seed,
                    "best_epoch": stopper.best_epoch,
                    "epochs_run": len(history),
                    "patience": cfg.patience,
                    "monitor": cfg.monitor,
                    "val_prauc": float(val["pr_auc"]),
                    "stopped_early": True,
                    "reason": (
                        f"EarlyStopping triggered after {len(history)} epochs "
                        f"(patience={cfg.patience}, best_epoch={stopper.best_epoch}, "
                        f"val_prauc={val['pr_auc']:.4f})."
                    ),
                }
                self.log(f"[OracleEarlyStopJSON] {json.dumps(oracle_diag)}")
                if cfg.save_dir:
                    out_p = Path(cfg.save_dir)
                    out_p.mkdir(parents=True, exist_ok=True)
                    (out_p / f"oracle_early_stop_s{cfg.seed}.json").write_text(
                        json.dumps(oracle_diag, indent=2), encoding="utf-8"
                    )

        return {
            "best_epoch": stopper.best_epoch, "epochs_run": len(history), "early_stop_metric": cfg.monitor,
            "stopped_early": stopped_early,
            "history": history, "val": val, "val_op": val_op, "val_threshold": thr,
            "nndf_prior_used_mean": nndf_prior_used_mean, "oracle_diag": oracle_diag,
            "train_seconds": time.perf_counter() - t0, "peak_vram_mb": peak_memory_mb(self.device),
        }


# --------------------------------------------------------------------------- #
# One benchmark run
# --------------------------------------------------------------------------- #
def run_one(
    cfg: Mapping[str, Any],
    processed_dir: str | Path,
    *,
    loss: str | None = None,
    oracle: bool = False,
    backbone: str | None = None,
    use_temporal: bool | None = None,
    lp: bool | None = None,
    seed: int | None = None,
    prior: float | None = None,          # tw_nndf prior override (prior-sensitivity group only)
    lr_nnpu_head: float | None = None,
    nnpu_warmup_epochs: int | None = None,
    maturity_window_days: float | None = None,
    use_delayed_val: bool | None = None,
    device: str = "auto",
    save_dir: str | None = None,
    max_train_batches: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train one configuration end to end; return ``{"row": flat dict for the results CSV, "details": ...}``."""
    pdir = Path(processed_dir)
    meta = read_meta(pdir)
    tcfg = TrainConfig.from_cfg(
        cfg, loss=loss, oracle=oracle, device=device, save_dir=save_dir,
        max_train_batches=max_train_batches, prior=prior,
        lr_nnpu_head=lr_nnpu_head,
        maturity_window_days=maturity_window_days,
        use_delayed_val=use_delayed_val,
        **({} if nnpu_warmup_epochs is None else {"nnpu_warmup_epochs": nnpu_warmup_epochs}),
        **({} if seed is None else {"seed": seed}),
    )
    set_seed(tcfg.seed)

    features_cfg = copy.deepcopy(dict(cfg.get("features", {})))
    if lp is not None:
        features_cfg["lp_features"] = {**(features_cfg.get("lp_features") or {}), "enabled": bool(lp)}
    sampler_cfg = dict(cfg["sampler"])
    dsets = load_phase_datasets(pdir, sampler_cfg, phases=("train", "val"), features_cfg=features_cfg,
                                expose_train_true_labels=oracle)
    train_ds, val_ds = dsets["train"], dsets["val"]

    model_cfg = dict(cfg["model"])
    if use_temporal is not None:
        model_cfg["use_temporal"] = use_temporal
    backbone = backbone or str(model_cfg.get("backbone", "sage"))
    model = FraudClassifier.from_config(model_cfg, in_dim=train_ds.model_in_dim,  # 457, or 461 with LP features
                                        entity_vocab_sizes=entity_vocab_sizes_from_meta(meta), conv_type=backbone)
    loss_fn, info = build_training_loss(tcfg, train_ds, meta, val_ds=val_ds)

    lp_on = train_ds.lp_features is not None
    gru_on = bool(model_cfg.get("use_temporal", True))
    label = "oracle" if oracle else tcfg.loss
    run_id = make_run_id(pdir.name, label, backbone, gru_on, lp_on, tcfg.seed)
    log(f"[{run_id}] Architecture: GRU={gru_on}, LP={lp_on}")
    log(f"[{run_id}] in_dim={train_ds.model_in_dim} params={model.num_parameters():,} info={info}")

    trainer = Trainer(model, loss_fn, train_ds, val_ds, tcfg, log=log)
    fit = trainer.fit()
    if fit.get("nndf_prior_used_mean") is not None:
        info["nndf_prior_used_mean"] = fit["nndf_prior_used_mean"]
    elif label == "tw_nndf" and info.get("prior") is not None:
        info["nndf_prior_used_mean"] = float(info["prior"])
    trainer.train_ds = trainer.val_ds = None   # Trainer holds references: drop them or `del` frees nothing
    del dsets, train_ds, val_ds
    gc.collect()
    test_ds = load_phase_datasets(pdir, sampler_cfg, phases=("test",), features_cfg=features_cfg)["test"]
    scores_path = (
        (Path(save_dir) / "test_scores.npz")
        if save_dir
        else (Path(cfg.get("paths", {}).get("results_dir", "results")) / "runs" / f"{run_id}_test_scores.npz")
    )
    test = trainer.evaluate_test(test_ds, fit["val_threshold"], save_scores_path=scores_path)
    log(f"[{run_id}] epochs_run={fit['epochs_run']} best_epoch={fit['best_epoch']} early_stop_metric={tcfg.monitor}")

    row = {
        "run_id": run_id, "delay": pdir.name, "loss": label, "oracle": oracle, "backbone": backbone,
        "use_temporal": gru_on, "lp_features": lp_on, "seed": tcfg.seed, "in_dim": model.backbone.txn_in[0].in_features,
        "n_params": model.num_parameters(), "prereg_status": PREREG_STATUS,
        "best_epoch": fit["best_epoch"], "epochs_run": fit["epochs_run"], "early_stop_metric": tcfg.monitor,
        "val_pr_auc": fit["val"]["pr_auc"], "val_roc_auc": fit["val"]["roc_auc"],
        "test_pr_auc": test["pr_auc"], "test_roc_auc": test["roc_auc"],
        "test_recall_at_fpr": test["recall_at_fpr"],            # recall at validation-fitted threshold
        "test_recall_at_valthr": test["op_recall"], "test_fpr_at_valthr": test["op_fpr"],
        "test_efl": test["op_efl"], "test_efl_ratio": test["op_efl_ratio"],
        "nndf_prior_pooled": info.get("prior_pooled"),
        "nndf_prior_unlabeled_raw": info.get("prior_unlabeled_raw"),
        "nndf_prior_used_mean": info.get("nndf_prior_used_mean"),
        "train_seconds": fit["train_seconds"],
        "peak_vram_alloc_mb": None if fit["peak_vram_mb"] is None else fit["peak_vram_mb"]["allocated"],
    }
    return {"row": row, "details": {"info": info, "fit": fit, "test": test, "cfg": asdict(tcfg)}}


__all__ = ["TrainConfig", "build_training_loss", "compute_batch_loss", "predict", "Trainer", "run_one"]