"""Sprint 1 verification tests: proto stubs, UCI dataset integrity, split hygiene,
ONNX parity (< 1e-5), and evaluation_summary.json single source of truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import torch

from crystal_ml.data.dataset import (
    CANONICAL_COLUMNS,
    CANONICAL_FEATURES,
    EXPECTED_ROWS,
    TARGET_COL,
    load_or_download_uci_dataset,
    load_splits,
    validate_schema,
)
from crystal_ml.grpc_gen import credit_risk_pb2, credit_risk_pb2_grpc
from crystal_ml.pipeline.features import transform_to_float32
from crystal_ml.pipeline.train import CreditRiskMLP, predict_mlp_proba

ML_ENGINE_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ML_ENGINE_ROOT / "artifacts" / "models"
REPORTS_DIR = ML_ENGINE_ROOT / "artifacts" / "reports"


def test_grpc_stubs_importable() -> None:
    assert hasattr(credit_risk_pb2, "CreditFeatures")
    assert hasattr(credit_risk_pb2, "ScoreRequest")
    assert hasattr(credit_risk_pb2, "ScoreResponse")
    assert hasattr(credit_risk_pb2_grpc, "CreditRiskServiceStub")
    assert hasattr(credit_risk_pb2_grpc, "CreditRiskServiceServicer")

    # Confirm no raw PII fields exist in CreditFeatures proto message
    field_names = {f.name for f in credit_risk_pb2.CreditFeatures.DESCRIPTOR.fields}
    for forbidden in ("name", "full_name", "nik", "account_number", "email", "phone"):
        assert forbidden not in field_names


def test_uci_dataset_integrity() -> None:
    df = load_or_download_uci_dataset()
    validate_schema(df)
    assert len(df) == EXPECTED_ROWS
    assert list(df.columns) == CANONICAL_COLUMNS
    assert len(CANONICAL_FEATURES) == 23


def test_stratified_splits_no_leakage() -> None:
    train_df, val_df, test_df = load_splits()
    assert len(train_df) == 21_000
    assert len(val_df) == 4_500
    assert len(test_df) == 4_500

    train_ids = set(train_df["ROW_ID"].tolist())
    val_ids = set(val_df["ROW_ID"].tolist())
    test_ids = set(test_df["ROW_ID"].tolist())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids | val_ids | test_ids) == EXPECTED_ROWS

    # Stratified class balance preserved within 0.5%
    r_train = float(train_df[TARGET_COL].mean())
    r_val = float(val_df[TARGET_COL].mean())
    r_test = float(test_df[TARGET_COL].mean())
    assert abs(r_train - r_val) < 0.005
    assert abs(r_train - r_test) < 0.005


def test_onnx_files_exist_and_parity() -> None:
    _, _, test_df = load_splits()
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    X_test_f32 = transform_to_float32(preprocessor, test_df)

    # Check Logistic Regression
    lr_native = joblib.load(MODELS_DIR / "logistic_regression.joblib").predict_proba(X_test_f32)
    lr_sess = ort.InferenceSession(str(MODELS_DIR / "logistic_regression.onnx"), providers=["CPUExecutionProvider"])
    lr_onnx = np.asarray(lr_sess.run(None, {lr_sess.get_inputs()[0].name: X_test_f32})[1], dtype=np.float64)
    assert float(np.max(np.abs(lr_native - lr_onnx))) < 1e-5

    # Check LightGBM
    lgbm_native = joblib.load(MODELS_DIR / "lightgbm.joblib").predict_proba(X_test_f32)
    lgbm_sess = ort.InferenceSession(str(MODELS_DIR / "lightgbm.onnx"), providers=["CPUExecutionProvider"])
    lgbm_onnx = np.asarray(lgbm_sess.run(None, {lgbm_sess.get_inputs()[0].name: X_test_f32})[1], dtype=np.float64)
    assert float(np.max(np.abs(lgbm_native - lgbm_onnx))) < 1e-5

    # Check PyTorch MLP
    ckpt = torch.load(MODELS_DIR / "mlp_deep_learning.pt", map_location="cpu", weights_only=True)
    mlp = CreditRiskMLP(ckpt["in_features"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp_native = predict_mlp_proba(mlp, X_test_f32).astype(np.float64)
    mlp_sess = ort.InferenceSession(str(MODELS_DIR / "mlp_deep_learning.onnx"), providers=["CPUExecutionProvider"])
    mlp_onnx = np.asarray(mlp_sess.run(None, {mlp_sess.get_inputs()[0].name: X_test_f32})[0], dtype=np.float64)
    assert float(np.max(np.abs(mlp_native - mlp_onnx))) < 1e-5


def test_evaluation_summary_schema() -> None:
    summary_path = REPORTS_DIR / "evaluation_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["dataset"]["total_rows"] == EXPECTED_ROWS
    assert set(summary["models"].keys()) == {"logistic_regression", "lightgbm", "mlp_deep_learning"}
    assert summary["champion_key"] in summary["models"]

    for key, info in summary["models"].items():
        tm = info["test_metrics"]
        bm = info["benchmark"]
        assert 0.0 < tm["recall"] <= 1.0, f"Invalid recall for {key}"
        assert 0.0 < tm["pr_auc"] <= 1.0, f"Invalid pr_auc for {key}"
        assert tm["approve_threshold"] < tm["reject_threshold"]
        assert info["onnx"]["passed_parity"] is True
        assert info["onnx"]["max_abs_diff"] < 1e-5
        assert bm["onnx_p95_ms"] > 0.0
        assert bm["onnx_throughput_per_sec"] > 0.0

    # Baseline stats saved for Sprint 2 PSI monitoring
    assert (REPORTS_DIR / "baseline_stats.json").exists()
