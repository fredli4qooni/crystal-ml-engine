"""Export trained Logistic Regression, LightGBM, and PyTorch MLP models to ONNX
and verify numerical parity (max absolute diff < 1e-5) on the entire holdout test set.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMlFloatTensorType
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType

from crystal_ml.data.dataset import DEFAULT_PROCESSED_DIR, load_splits
from crystal_ml.pipeline.features import transform_to_float32
from crystal_ml.pipeline.train import (
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    CreditRiskMLP,
    predict_mlp_proba,
)

PARITY_TOLERANCE = 1e-5
ONNX_OPSET = 15


class ExportableMLP(nn.Module):
    """Wraps CreditRiskMLP with softmax so ONNX output matches [N, 2] probabilities."""

    def __init__(self, base: CreditRiskMLP) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.base(x), dim=1)


def _run_onnx_proba(onnx_path: Path, X_f32: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: X_f32})
    # For sklearn/lgbm classifiers, output[1] is probability tensor when zipmap=False.
    # For PyTorch ExportableMLP, output[0] is probability tensor [N, 2].
    if len(outputs) == 1:
        probs = np.asarray(outputs[0], dtype=np.float32)
    else:
        probs = np.asarray(outputs[1], dtype=np.float32)
    if probs.ndim != 2 or probs.shape[1] != 2:
        raise ValueError(f"Output ONNX {onnx_path.name} tidak berbentuk [N, 2], ditemukan {probs.shape}")
    return probs


def export_logistic_regression(models_dir: Path, input_dim: int) -> Path:
    lr_model = joblib.load(models_dir / "logistic_regression.joblib")
    out_path = models_dir / "logistic_regression.onnx"
    onnx_model = convert_sklearn(
        lr_model,
        initial_types=[("features", SklFloatTensorType([None, input_dim]))],
        options={id(lr_model): {"zipmap": False}},
        target_opset=ONNX_OPSET,
    )
    onnx.save_model(onnx_model, str(out_path))
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def export_lightgbm(models_dir: Path, input_dim: int) -> Path:
    lgbm_model = joblib.load(models_dir / "lightgbm.joblib")
    out_path = models_dir / "lightgbm.onnx"
    onnx_model = convert_lightgbm(
        lgbm_model,
        initial_types=[("features", OnnxMlFloatTensorType([None, input_dim]))],
        target_opset=ONNX_OPSET,
        zipmap=False,
    )
    onnx.save_model(onnx_model, str(out_path))
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def export_mlp(models_dir: Path, input_dim: int) -> Path:
    ckpt = torch.load(models_dir / "mlp_deep_learning.pt", map_location="cpu", weights_only=True)
    base = CreditRiskMLP(ckpt["in_features"])
    base.load_state_dict(ckpt["state_dict"])
    base.eval()

    exportable = ExportableMLP(base)
    exportable.eval()

    dummy = torch.zeros((1, input_dim), dtype=torch.float32)
    out_path = models_dir / "mlp_deep_learning.onnx"
    torch.onnx.export(
        exportable,
        dummy,
        str(out_path),
        input_names=["features"],
        output_names=["probabilities"],
        dynamic_axes={"features": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
        opset_version=ONNX_OPSET,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def export_and_verify_all(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    _, _, test_df = load_splits(processed_dir)
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    X_test_f32 = transform_to_float32(preprocessor, test_df)
    input_dim = int(X_test_f32.shape[1])

    results: dict[str, Any] = {}

    # 1. Logistic Regression
    lr_path = export_logistic_regression(models_dir, input_dim)
    lr_native = joblib.load(models_dir / "logistic_regression.joblib").predict_proba(X_test_f32).astype(np.float64)
    lr_onnx = _run_onnx_proba(lr_path, X_test_f32).astype(np.float64)
    lr_diff = float(np.max(np.abs(lr_native - lr_onnx)))
    results["logistic_regression"] = {
        "onnx_file": lr_path.name,
        "onnx_size_bytes": int(lr_path.stat().st_size),
        "test_rows_checked": int(len(X_test_f32)),
        "max_abs_diff": lr_diff,
        "passed_parity": bool(lr_diff < PARITY_TOLERANCE),
    }

    # 2. LightGBM
    lgbm_path = export_lightgbm(models_dir, input_dim)
    lgbm_native = joblib.load(models_dir / "lightgbm.joblib").predict_proba(X_test_f32).astype(np.float64)
    lgbm_onnx = _run_onnx_proba(lgbm_path, X_test_f32).astype(np.float64)
    lgbm_diff = float(np.max(np.abs(lgbm_native - lgbm_onnx)))
    results["lightgbm"] = {
        "onnx_file": lgbm_path.name,
        "onnx_size_bytes": int(lgbm_path.stat().st_size),
        "test_rows_checked": int(len(X_test_f32)),
        "max_abs_diff": lgbm_diff,
        "passed_parity": bool(lgbm_diff < PARITY_TOLERANCE),
    }

    # 3. PyTorch MLP
    mlp_path = export_mlp(models_dir, input_dim)
    ckpt = torch.load(models_dir / "mlp_deep_learning.pt", map_location="cpu", weights_only=True)
    mlp_base = CreditRiskMLP(ckpt["in_features"])
    mlp_base.load_state_dict(ckpt["state_dict"])
    mlp_native = predict_mlp_proba(mlp_base, X_test_f32).astype(np.float64)
    mlp_onnx = _run_onnx_proba(mlp_path, X_test_f32).astype(np.float64)
    mlp_diff = float(np.max(np.abs(mlp_native - mlp_onnx)))
    results["mlp_deep_learning"] = {
        "onnx_file": mlp_path.name,
        "onnx_size_bytes": int(mlp_path.stat().st_size),
        "test_rows_checked": int(len(X_test_f32)),
        "max_abs_diff": mlp_diff,
        "passed_parity": bool(mlp_diff < PARITY_TOLERANCE),
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "opset": ONNX_OPSET,
        "tolerance": PARITY_TOLERANCE,
        "models": results,
    }

    out_path = reports_dir / "onnx_parity.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("ONNX_EXPORT_COMPLETE")
    for key, info in results.items():
        status = "PASS" if info["passed_parity"] else "FAIL"
        print(
            f"  [{key}] {info['onnx_file']} | size={info['onnx_size_bytes']} B | "
            f"max_abs_diff={info['max_abs_diff']:.2e} | parity={status}"
        )
        if not info["passed_parity"]:
            raise AssertionError(
                f"Paritas ONNX gagal untuk {key}: max_abs_diff={info['max_abs_diff']:.2e} >= {PARITY_TOLERANCE}"
            )

    return payload


if __name__ == "__main__":
    export_and_verify_all()
