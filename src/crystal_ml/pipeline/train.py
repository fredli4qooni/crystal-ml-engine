"""Train three credit risk models (Logistic Regression baseline, LightGBM, PyTorch MLP),
tune thresholds on validation split, and evaluate honestly on the holdout test split.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from crystal_ml.data.dataset import (
    DEFAULT_PROCESSED_DIR,
    TARGET_COL,
    load_splits,
)
from crystal_ml.pipeline.features import (
    CATEGORICAL_FEATURES,
    ENGINEERED_FEATURES,
    NUMERIC_FEATURES,
    add_engineered_features,
    build_preprocessor,
    transform_to_float32,
)

SEED = 42
ML_ENGINE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = ML_ENGINE_ROOT / "artifacts" / "models"
DEFAULT_REPORTS_DIR = ML_ENGINE_ROOT / "artifacts" / "reports"
TARGET_VAL_RECALL = 0.72


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CreditRiskMLP(nn.Module):
    """Multi-layer perceptron for binary credit default probability."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict_mlp_proba(model: CreditRiskMLP, X_f32: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_f32))
        probs = torch.softmax(logits, dim=1).numpy()
    return np.ascontiguousarray(probs, dtype=np.float32)


def tune_thresholds(y_val: np.ndarray, val_probs_pos: np.ndarray, target_recall: float = TARGET_VAL_RECALL) -> tuple[float, float]:
    """Select reject threshold on validation set maximizing F1 subject to recall >= target_recall."""
    grid = np.arange(0.15, 0.86, 0.01)
    best_meeting: tuple[float, float, float] | None = None  # (f1, recall, threshold)
    best_fallback: tuple[float, float, float] | None = None  # (recall, f1, threshold)

    for thr in grid:
        preds = (val_probs_pos >= thr).astype(np.int64)
        rec = float(recall_score(y_val, preds, zero_division=0))
        prec = float(precision_score(y_val, preds, zero_division=0))
        f1 = float(f1_score(y_val, preds, zero_division=0))

        if rec >= target_recall:
            candidate = (f1, rec, float(thr))
            if best_meeting is None or candidate > best_meeting:
                best_meeting = candidate

        if prec >= 0.25:
            fb = (rec, f1, float(thr))
            if best_fallback is None or fb > best_fallback:
                best_fallback = fb

    if best_meeting is not None:
        reject_thr = round(best_meeting[2], 4)
    elif best_fallback is not None:
        reject_thr = round(best_fallback[2], 4)
    else:
        reject_thr = 0.55

    approve_thr = round(max(0.18, min(0.35, reject_thr - 0.18)), 4)
    return approve_thr, reject_thr


def evaluate_predictions(
    y_true: np.ndarray,
    probs_pos: np.ndarray,
    approve_thr: float,
    reject_thr: float,
) -> dict[str, Any]:
    preds = (probs_pos >= reject_thr).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    tier_approve = int((probs_pos < approve_thr).sum())
    tier_review = int(((probs_pos >= approve_thr) & (probs_pos < reject_thr)).sum())
    tier_reject = int((probs_pos >= reject_thr).sum())

    return {
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probs_pos)), 6),
        "pr_auc": round(float(average_precision_score(y_true, probs_pos)), 6),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "approve_threshold": approve_thr,
        "reject_threshold": reject_thr,
        "risk_tier_distribution": {
            "approve": tier_approve,
            "manual_review": tier_review,
            "reject": tier_reject,
        },
    }


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
        C=0.5,
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    max_epochs: int = 35,
    batch_size: int = 256,
    patience: int = 6,
) -> tuple[CreditRiskMLP, dict[str, Any]]:
    set_seed(SEED)
    in_features = X_train.shape[1]
    model = CreditRiskMLP(in_features)

    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - pos_count)
    weight_pos = neg_count / max(pos_count, 1.0)
    class_weights = torch.tensor([1.0, weight_pos], dtype=torch.float32)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.int64)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_pr_auc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)

        avg_train_loss = total_loss / len(y_train)
        val_probs = predict_mlp_proba(model, X_val)[:, 1]
        val_pr_auc = float(average_precision_score(y_val, val_probs))
        val_roc_auc = float(roc_auc_score(y_val, val_probs))
        scheduler.step(val_pr_auc)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val_pr_auc": round(val_pr_auc, 5),
                "val_roc_auc": round(val_roc_auc, 5),
            }
        )

        if val_pr_auc > best_pr_auc + 1e-5:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(best_pr_auc, 6),
        "epochs_run": len(history),
        "history": history,
    }


def train_all_models(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    set_seed(SEED)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_splits(processed_dir)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    # Fit preprocessor strictly on the training split
    preprocessor = build_preprocessor()
    enriched_train = add_engineered_features(train_df)
    preprocessor.fit(enriched_train)

    X_train_f32 = transform_to_float32(preprocessor, train_df)
    X_val_f32 = transform_to_float32(preprocessor, val_df)
    X_test_f32 = transform_to_float32(preprocessor, test_df)

    feature_names_out = [str(name) for name in preprocessor.get_feature_names_out()]

    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    feature_metadata = {
        "input_dim": int(X_train_f32.shape[1]),
        "feature_names_out": feature_names_out,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "engineered_features": ENGINEERED_FEATURES,
    }
    (models_dir / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, indent=2),
        encoding="utf-8",
    )

    models_report: dict[str, Any] = {}

    # 1. Logistic Regression (Baseline)
    print("Melatih model 1/3: Logistic Regression (baseline)...")
    lr_model = train_logistic_regression(X_train_f32, y_train)
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib")
    lr_val_prob = lr_model.predict_proba(X_val_f32)[:, 1]
    lr_test_prob = lr_model.predict_proba(X_test_f32)[:, 1]
    lr_app_t, lr_rej_t = tune_thresholds(y_val, lr_val_prob)
    models_report["logistic_regression"] = {
        "model_version": "lr-v1.0.0",
        "model_name": "Logistic Regression (Baseline)",
        "architecture": "logistic_regression",
        "val_metrics": evaluate_predictions(y_val, lr_val_prob, lr_app_t, lr_rej_t),
        "test_metrics": evaluate_predictions(y_test, lr_test_prob, lr_app_t, lr_rej_t),
    }

    # 2. LightGBM (Candidate Champion)
    print("Melatih model 2/3: LightGBM...")
    lgbm_model = train_lightgbm(X_train_f32, y_train, X_val_f32, y_val)
    joblib.dump(lgbm_model, models_dir / "lightgbm.joblib")
    lgbm_val_prob = lgbm_model.predict_proba(X_val_f32)[:, 1]
    lgbm_test_prob = lgbm_model.predict_proba(X_test_f32)[:, 1]
    lgbm_app_t, lgbm_rej_t = tune_thresholds(y_val, lgbm_val_prob)
    models_report["lightgbm"] = {
        "model_version": "lgbm-v1.0.0",
        "model_name": "LightGBM Gradient Boosting",
        "architecture": "lightgbm",
        "best_iteration": int(lgbm_model.best_iteration_ or lgbm_model.n_estimators),
        "val_metrics": evaluate_predictions(y_val, lgbm_val_prob, lgbm_app_t, lgbm_rej_t),
        "test_metrics": evaluate_predictions(y_test, lgbm_test_prob, lgbm_app_t, lgbm_rej_t),
    }

    # 3. PyTorch MLP (Deep Learning)
    print("Melatih model 3/3: PyTorch MLP (Deep Learning)...")
    mlp_model, mlp_train_info = train_mlp(X_train_f32, y_train, X_val_f32, y_val)
    torch.save(
        {
            "in_features": int(X_train_f32.shape[1]),
            "state_dict": mlp_model.state_dict(),
        },
        models_dir / "mlp_deep_learning.pt",
    )
    mlp_val_prob = predict_mlp_proba(mlp_model, X_val_f32)[:, 1]
    mlp_test_prob = predict_mlp_proba(mlp_model, X_test_f32)[:, 1]
    mlp_app_t, mlp_rej_t = tune_thresholds(y_val, mlp_val_prob)
    models_report["mlp_deep_learning"] = {
        "model_version": "mlp-v1.0.0",
        "model_name": "PyTorch MLP Neural Network",
        "architecture": "mlp_deep_learning",
        "training_info": mlp_train_info,
        "val_metrics": evaluate_predictions(y_val, mlp_val_prob, mlp_app_t, mlp_rej_t),
        "test_metrics": evaluate_predictions(y_test, mlp_test_prob, mlp_app_t, mlp_rej_t),
    }

    # Select champion based on validation PR-AUC (primary) & F1 (tie-breaker), excluding baseline if beaten
    ranked = sorted(
        models_report.items(),
        key=lambda kv: (kv[1]["val_metrics"]["pr_auc"], kv[1]["val_metrics"]["f1"]),
        reverse=True,
    )
    champion_key = ranked[0][0]
    challenger_key = ranked[1][0]

    for key, info in models_report.items():
        if key == champion_key:
            info["role"] = "champion"
        elif key == challenger_key:
            info["role"] = "challenger"
        elif key == "logistic_regression":
            info["role"] = "baseline"
        else:
            info["role"] = "archived"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "dataset": {
            "name": "UCI Default of Credit Card Clients (OpenML ID 42477)",
            "total_rows": int(len(train_df) + len(val_df) + len(test_df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "positive_rate": round(
                float((y_train.sum() + y_val.sum() + y_test.sum()) / (len(y_train) + len(y_val) + len(y_test))),
                6,
            ),
            "input_dim": int(X_train_f32.shape[1]),
        },
        "target_val_recall": TARGET_VAL_RECALL,
        "champion_key": champion_key,
        "challenger_key": challenger_key,
        "models": models_report,
    }

    out_path = reports_dir / "training_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("TRAINING_COMPLETE")
    print(f"  Champion   : {champion_key} ({models_report[champion_key]['model_version']})")
    print(f"  Challenger : {challenger_key} ({models_report[challenger_key]['model_version']})")
    for key, info in models_report.items():
        tm = info["test_metrics"]
        print(
            f"  [{key}] role={info['role']} | recall={tm['recall']:.4f} | "
            f"prec={tm['precision']:.4f} | f1={tm['f1']:.4f} | "
            f"roc_auc={tm['roc_auc']:.4f} | pr_auc={tm['pr_auc']:.4f} | "
            f"thr=({tm['approve_threshold']}, {tm['reject_threshold']})"
        )

    return payload


if __name__ == "__main__":
    train_all_models()
