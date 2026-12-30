"""Low-latency model explainability (TreeSHAP, Linear SHAP, Integrated Gradients,
and batched ONNX occlusion fallback) with Indonesian natural-language explanations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from crystal_ml.data.dataset import load_splits
from crystal_ml.pipeline.features import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS_ID,
    add_engineered_features,
    transform_to_float32,
)
from crystal_ml.pipeline.train import CreditRiskMLP
from crystal_ml.serving.model_manager import ModelManager

EDUCATION_LABELS = {1: "Pascasarjana", 2: "Sarjana", 3: "SMA", 4: "Lainnya"}
MARRIAGE_LABELS = {1: "Menikah", 2: "Lajang", 3: "Lainnya"}
SEX_LABELS = {1: "Laki-laki", 2: "Perempuan"}


def _parent_feature_name(encoded_name: str) -> str:
    for cat in CATEGORICAL_FEATURES:
        if encoded_name.startswith(f"{cat}_"):
            return cat
    return encoded_name


def _format_num_id(val: float, decimals: int = 0) -> str:
    if decimals == 0:
        return f"{val:,.0f}".replace(",", ".")
    return f"{val:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _build_explanation_sentence(
    feature_name: str,
    enriched_row: dict[str, float],
    impact_value: float,
) -> tuple[str, str]:
    label_id = FEATURE_LABELS_ID.get(feature_name, feature_name)
    is_up = impact_value >= 0
    effect = "meningkatkan risiko gagal bayar" if is_up else "membantu menurunkan risiko gagal bayar"

    val = float(enriched_row.get(feature_name, 0.0))

    if feature_name in ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"):
        if val <= -1:
            return label_id, f"{label_id} tercatat dibayar lunas tepat waktu sehingga {effect}."
        if val == 0:
            return label_id, f"{label_id} tercatat pembayaran revolving lancar sehingga {effect}."
        return (
            label_id,
            f"{label_id} menunjukkan keterlambatan {int(round(val))} bulan sehingga {effect}.",
        )

    if feature_name in ("UTIL_RATIO_1", "UTIL_RATIO_MEAN_6M", "PAY_TO_BILL_RATIO_1", "PAY_TO_BILL_RATIO_6M", "BILL_GROWTH_RATIO"):
        pct = _format_num_id(val * 100.0, 1)
        return label_id, f"{label_id} sebesar {pct}% {effect}."

    if feature_name == "PAY_DELAY_COUNT":
        return label_id, f"{label_id} sebanyak {int(round(val))} bulan dalam 6 bulan terakhir {effect}."

    if feature_name in ("PAY_DELAY_MEAN", "PAY_DELAY_MAX", "PAY_DELAY_TREND"):
        return label_id, f"{label_id} sebesar {_format_num_id(val, 2)} bulan {effect}."

    if feature_name in ("LIMIT_BAL",) or feature_name.startswith("BILL_AMT") or feature_name.startswith("PAY_AMT"):
        return label_id, f"{label_id} sebesar {_format_num_id(val, 0)} {effect}."

    if feature_name == "AGE":
        return label_id, f"{label_id} ({int(round(val))} tahun) {effect}."

    if feature_name == "EDUCATION":
        edu_label = EDUCATION_LABELS.get(int(round(val)), "Lainnya")
        return label_id, f"{label_id} ({edu_label}) {effect}."

    if feature_name == "MARRIAGE":
        mar_label = MARRIAGE_LABELS.get(int(round(val)), "Lainnya")
        return label_id, f"{label_id} ({mar_label}) {effect}."

    if feature_name == "SEX":
        sex_label = SEX_LABELS.get(int(round(val)), "Lainnya")
        return label_id, f"Atribut {label_id} ({sex_label}) {effect}; perlu dipantau dalam audit keadilan."

    return label_id, f"{label_id} sebesar {_format_num_id(val, 2)} {effect}."


class CreditRiskExplainer:
    """Computes fast feature attributions and translates Top-5 drivers into Indonesian."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self.feature_names_out: list[str] = list(model_manager.feature_metadata["feature_names_out"])
        self.baseline_cache_path: Path = model_manager.reports_dir / "explainer_baseline.json"
        self.baseline_mean: np.ndarray = self._load_or_compute_baseline()

        self._native_models: dict[str, Any] = {}
        self._load_available_native_models()

    def _load_or_compute_baseline(self) -> np.ndarray:
        if self.baseline_cache_path.exists():
            data = json.loads(self.baseline_cache_path.read_text(encoding="utf-8"))
            vec = np.asarray(data["baseline_mean"], dtype=np.float32)
            if len(vec) == len(self.feature_names_out):
                return vec

        train_df, _, _ = load_splits(self.model_manager.processed_dir)
        X_train_f32 = transform_to_float32(self.model_manager.preprocessor, train_df)
        mean_vec = X_train_f32.mean(axis=0).astype(np.float32)

        self.baseline_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_cache_path.write_text(
            json.dumps({"baseline_mean": [round(float(v), 6) for v in mean_vec.tolist()]}, indent=2),
            encoding="utf-8",
        )
        return mean_vec

    def _load_available_native_models(self) -> None:
        models_dir = self.model_manager.models_dir

        lr_path = models_dir / "logistic_regression.joblib"
        if lr_path.exists():
            self._native_models["lr-v1.0.0"] = joblib.load(lr_path)

        lgbm_path = models_dir / "lightgbm.joblib"
        if lgbm_path.exists():
            self._native_models["lgbm-v1.0.0"] = joblib.load(lgbm_path)

        mlp_path = models_dir / "mlp_deep_learning.pt"
        if mlp_path.exists():
            ckpt = torch.load(mlp_path, map_location="cpu", weights_only=True)
            mlp = CreditRiskMLP(ckpt["in_features"])
            mlp.load_state_dict(ckpt["state_dict"])
            mlp.eval()
            self._native_models["mlp-v1.0.0"] = mlp

    def _integrated_gradients_mlp(self, model: CreditRiskMLP, x_f32: np.ndarray, steps: int = 16) -> np.ndarray:
        baseline = self.baseline_mean[None, :]
        alphas = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
        scaled_np = baseline + alphas * (x_f32 - baseline)
        scaled = torch.from_numpy(scaled_np).requires_grad_(True)

        logits = model(scaled)
        probs = torch.softmax(logits, dim=1)[:, 1]
        probs.sum().backward()

        avg_grad = scaled.grad.detach().numpy().mean(axis=0)
        attributions = (x_f32[0] - self.baseline_mean) * avg_grad
        return np.asarray(attributions, dtype=np.float64)

    def _onnx_occlusion_fallback(self, version: str, x_f32: np.ndarray) -> np.ndarray:
        sess = self.model_manager.get_onnx_session(version)
        input_name = sess.get_inputs()[0].name
        dim = x_f32.shape[1]

        batch = np.repeat(x_f32, dim + 1, axis=0)
        for i in range(dim):
            batch[i + 1, i] = self.baseline_mean[i]

        outputs = sess.run(None, {input_name: np.ascontiguousarray(batch, dtype=np.float32)})
        probs = np.asarray(outputs[-1], dtype=np.float64)[:, 1]
        base_prob = probs[0]
        return base_prob - probs[1:]

    def explain_single(
        self,
        model_version: str,
        architecture: str,
        features_dict: dict[str, Any],
        X_f32: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        import pandas as pd

        x_row = np.ascontiguousarray(X_f32[:1], dtype=np.float32)
        native = self._native_models.get(model_version)

        if architecture == "lightgbm" and native is not None:
            raw = np.asarray(native.booster_.predict(x_row, pred_contrib=True), dtype=np.float64)
            attributions = raw[0, :-1]
        elif architecture == "logistic_regression" and native is not None:
            coef = np.asarray(native.coef_[0], dtype=np.float64)
            attributions = coef * (x_row[0].astype(np.float64) - self.baseline_mean.astype(np.float64))
        elif architecture == "mlp_deep_learning" and native is not None:
            attributions = self._integrated_gradients_mlp(native, x_row, steps=16)
        else:
            attributions = self._onnx_occlusion_fallback(model_version, x_row)

        # Clean any non-finite edge cases defensively
        attributions = np.nan_to_num(attributions, nan=0.0, posinf=0.0, neginf=0.0)

        # Aggregate one-hot encoded categorical columns back to canonical parent features
        grouped: dict[str, float] = {}
        for idx, encoded_name in enumerate(self.feature_names_out):
            parent = _parent_feature_name(encoded_name)
            grouped[parent] = grouped.get(parent, 0.0) + float(attributions[idx])

        enriched_df = add_engineered_features(pd.DataFrame([features_dict]))
        enriched_row = {k: float(v) for k, v in enriched_df.iloc[0].to_dict().items()}

        top_features = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        explanations: list[dict[str, Any]] = []
        for feat_name, impact in top_features:
            label_id, sentence = _build_explanation_sentence(feat_name, enriched_row, impact)
            explanations.append(
                {
                    "feature_name": feat_name,
                    "label_id": label_id,
                    "impact_value": round(float(impact), 6),
                    "direction": "INCREASE_RISK" if impact >= 0 else "DECREASE_RISK",
                    "explanation_id": sentence,
                }
            )
        return explanations
