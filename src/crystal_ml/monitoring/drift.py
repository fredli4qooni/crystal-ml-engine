"""PSI feature drift and score drift monitor with data_drift and concept_drift simulation."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crystal_ml.data.dataset import CANONICAL_FEATURES, TARGET_COL, load_splits
from crystal_ml.pipeline.features import FEATURE_LABELS_ID, add_engineered_features
from crystal_ml.serving.model_manager import ModelManager

PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
CONCEPT_DRIFT_RATE_WARNING = 0.05
CONCEPT_DRIFT_RATE_CRITICAL = 0.10

MONITORED_FEATURES: list[str] = [
    "LIMIT_BAL",
    "AGE",
    "PAY_0",
    "BILL_AMT1",
    "PAY_AMT1",
    "UTIL_RATIO_1",
    "UTIL_RATIO_MEAN_6M",
    "PAY_DELAY_MEAN",
    "PAY_DELAY_MAX",
    "PAY_TO_BILL_RATIO_1",
    "PAY_TO_BILL_RATIO_6M",
    "BILL_GROWTH_RATIO",
]


def compute_psi(expected_props: np.ndarray, actual_props: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Population Stability Index sum((a - e) * ln(a / e))."""
    e = np.clip(np.asarray(expected_props, dtype=np.float64), eps, 1.0)
    a = np.clip(np.asarray(actual_props, dtype=np.float64), eps, 1.0)
    e = e / e.sum()
    a = a / a.sum()
    psi = float(np.sum((a - e) * np.log(a / e)))
    return max(0.0, psi)


def classify_psi_status(psi_value: float) -> str:
    if psi_value >= PSI_CRITICAL_THRESHOLD:
        return "CRITICAL"
    if psi_value >= PSI_WARNING_THRESHOLD:
        return "WARNING"
    return "NORMAL"


def _compute_feature_psi(stats: dict[str, Any], values: np.ndarray) -> float:
    if stats["type"] == "discrete":
        ref_vals = stats["values"]
        expected = np.asarray(stats["proportions"], dtype=np.float64)
        actual_counts = np.array([np.sum(values == v) for v in ref_vals], dtype=np.float64)
        if actual_counts.sum() == 0:
            return 0.0
        actual_props = actual_counts / actual_counts.sum()
        return compute_psi(expected, actual_props)

    raw_edges = stats["bin_edges"]
    edges = [
        -np.inf
        if (idx == 0 and e is None)
        else (np.inf if (idx == len(raw_edges) - 1 and e is None) else float(e))
        for idx, e in enumerate(raw_edges)
    ]
    expected = np.asarray(stats["proportions"], dtype=np.float64)
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    if total == 0:
        return 0.0
    actual_props = counts / total
    return compute_psi(expected, actual_props)


def generate_scenario_samples(
    scenario: str,
    test_df: pd.DataFrame,
    n_samples: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, float | None]:
    rng = np.random.default_rng(seed)
    take = min(n_samples, len(test_df))
    idx = rng.choice(len(test_df), size=take, replace=False)
    sample_df = test_df.iloc[idx][CANONICAL_FEATURES].copy().reset_index(drop=True)

    sc = (scenario or "normal").strip().lower()
    if sc == "data_drift":
        # Simulate macroeconomic credit stress shifting input distributions
        for i in range(1, 7):
            sample_df[f"BILL_AMT{i}"] = np.maximum(0.0, sample_df[f"BILL_AMT{i}"] * 1.75 + 25000.0)
        sample_df["LIMIT_BAL"] = np.maximum(10000.0, sample_df["LIMIT_BAL"] * 0.65)
        sample_df["PAY_0"] = np.clip(sample_df["PAY_0"] + rng.integers(1, 3, size=take), -2, 8)
        sample_df["PAY_2"] = np.clip(sample_df["PAY_2"] + rng.integers(0, 3, size=take), -2, 8)
        sample_df["PAY_AMT1"] = np.maximum(0.0, sample_df["PAY_AMT1"] * 0.55)
        return sample_df, None

    if sc == "concept_drift":
        # Input distribution stays similar, while delayed actual default rate jumps
        return sample_df, 0.38

    return sample_df, None


class DriftMonitor:
    """Computes feature PSI, score drift PSI, and drift diagnosis in Indonesian."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        baseline_path = Path(model_manager.reports_dir) / "baseline_stats.json"
        self.baseline_stats = json.loads(baseline_path.read_text(encoding="utf-8"))
        self.baseline_positive_rate = float(self.baseline_stats["positive_rate"])

        _, _, self.test_df = load_splits(model_manager.processed_dir)
        self.test_y = self.test_df[TARGET_COL].to_numpy(dtype=np.int64)
        self._score_baseline_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_baseline_score_distribution(self, model_version: str) -> tuple[np.ndarray, np.ndarray]:
        if model_version in self._score_baseline_cache:
            return self._score_baseline_cache[model_version]
        X_test_f32 = self.model_manager.features_to_matrix(self.test_df.to_dict(orient="records"))
        probs, _, _, _ = self.model_manager.predict_proba_matrix(X_test_f32, model_version=model_version)
        edges = np.unique(np.quantile(probs, np.linspace(0.0, 1.0, 11)))
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(probs, bins=edges)
        props = np.clip(counts / len(probs), 1e-6, 1.0)
        props = props / props.sum()
        self._score_baseline_cache[model_version] = (edges, props)
        return edges, props

    def analyze_drift(
        self,
        scenario: str = "normal",
        custom_samples: list[dict[str, Any]] | None = None,
        delayed_label_default_rate: float = 0.0,
    ) -> dict[str, Any]:
        sc = (scenario or "normal").strip().lower()
        if sc not in ("normal", "data_drift", "concept_drift"):
            raise ValueError(f"Skenario drift tidak dikenal: {sc}")

        if custom_samples:
            sample_df = pd.DataFrame(custom_samples, columns=CANONICAL_FEATURES)
            effective_delayed_rate = delayed_label_default_rate if delayed_label_default_rate > 0 else None
        else:
            sample_df, sim_rate = generate_scenario_samples(sc, self.test_df, n_samples=500, seed=42)
            effective_delayed_rate = (
                delayed_label_default_rate if delayed_label_default_rate > 0 else sim_rate
            )

        enriched = add_engineered_features(sample_df)
        feature_drifts: list[dict[str, Any]] = []

        for col in MONITORED_FEATURES:
            stats = self.baseline_stats["features"][col]
            vals = enriched[col].to_numpy(dtype=np.float64)
            psi_val = _compute_feature_psi(stats, vals)
            status = classify_psi_status(psi_val)
            feature_drifts.append(
                {
                    "feature_name": col,
                    "label_id": FEATURE_LABELS_ID.get(col, col),
                    "psi": round(float(psi_val), 6),
                    "baseline_mean": round(float(stats["mean"]), 4),
                    "current_mean": round(float(np.mean(vals)), 4),
                    "status": status,
                }
            )

        feature_drifts.sort(key=lambda item: item["psi"], reverse=True)
        top_psis = [item["psi"] for item in feature_drifts[:5]]
        overall_psi = float(np.mean(top_psis)) if top_psis else 0.0

        # Score drift PSI on active champion
        champ_ver = self.model_manager.get_health_info()["champion_version"]
        score_edges, score_expected = self._get_baseline_score_distribution(champ_ver)
        X_sample_f32 = self.model_manager.features_to_matrix(sample_df.to_dict(orient="records"))
        curr_probs, _, _, _ = self.model_manager.predict_proba_matrix(X_sample_f32, model_version=champ_ver)
        curr_counts, _ = np.histogram(curr_probs, bins=score_edges)
        curr_props = curr_counts / max(curr_counts.sum(), 1)
        score_drift_psi = compute_psi(score_expected, curr_props)

        # Evaluate concept drift from delayed actual labels if available
        rate_shift = 0.0
        if effective_delayed_rate is not None:
            rate_shift = abs(float(effective_delayed_rate) - self.baseline_positive_rate)

        feature_status = classify_psi_status(max(overall_psi, score_drift_psi))
        concept_status = "NORMAL"
        if rate_shift >= CONCEPT_DRIFT_RATE_CRITICAL:
            concept_status = "CRITICAL"
        elif rate_shift >= CONCEPT_DRIFT_RATE_WARNING:
            concept_status = "WARNING"

        severity_order = {"NORMAL": 0, "WARNING": 1, "CRITICAL": 2}
        if sc == "concept_drift" and effective_delayed_rate is not None and severity_order[concept_status] >= severity_order[feature_status]:
            final_status = concept_status
            retrain_recommended = final_status in ("WARNING", "CRITICAL")
            diagnosis_id = (
                f"Terdeteksi concept drift: sebaran fitur masukan relatif stabil "
                f"(PSI keseluruhan {overall_psi:.4f}), tetapi tingkat gagal bayar aktual tertunda "
                f"bergeser ke {effective_delayed_rate:.2%} dibanding baseline {self.baseline_positive_rate:.2%}."
            )
            recommended_action_id = (
                "Verifikasi perubahan perilaku pembayaran dan kualitas pelabelan tertunda, "
                "lalu jalankan pelatihan ulang berbasis pemicu dan uji kandidat di data uji terpisah "
                "sebelum rilis Canary."
            )
        elif feature_status == "CRITICAL":
            final_status = "CRITICAL"
            retrain_recommended = True
            top_feat = feature_drifts[0]
            diagnosis_id = (
                f"Terdeteksi data drift kritis: PSI keseluruhan mencapai {overall_psi:.4f} "
                f"dan score drift PSI {score_drift_psi:.4f}. Pergeseran terbesar terjadi pada "
                f"{top_feat['label_id']} (PSI {top_feat['psi']:.4f})."
            )
            recommended_action_id = (
                "Diagnosis terlebih dahulu apakah pergeseran berasal dari galat alur data, "
                "perubahan sistem hulu, atau perubahan bisnis nyata. Jika valid, jalankan "
                "pelatihan ulang kandidat Challenger dan pantau via rilis Canary."
            )
        elif feature_status == "WARNING" or concept_status == "WARNING":
            final_status = "WARNING"
            retrain_recommended = True
            diagnosis_id = (
                f"Peringatan awal pergeseran distribusi (PSI keseluruhan {overall_psi:.4f}, "
                f"score drift PSI {score_drift_psi:.4f}). Diperlukan pemantauan lebih ketat."
            )
            recommended_action_id = (
                "Periksa kualitas input dari sistem hulu dan siapkan evaluasi model kandidat "
                "apabila pergeseran berlanjut pada jendela pengamatan berikutnya."
            )
        else:
            final_status = "NORMAL"
            retrain_recommended = False
            diagnosis_id = (
                f"Distribusi fitur dan skor prediksi berada dalam batas stabil "
                f"(PSI keseluruhan {overall_psi:.4f}, score drift PSI {score_drift_psi:.4f})."
            )
            recommended_action_id = (
                "Lanjutkan pemantauan berkala tanpa perlu pelatihan ulang agar biaya komputasi tetap efisien."
            )

        return {
            "snapshot_id": f"drift-{uuid.uuid4().hex[:10]}",
            "scenario": sc,
            "model_version": champ_ver,
            "overall_psi": round(float(overall_psi), 6),
            "score_drift_psi": round(float(score_drift_psi), 6),
            "status": final_status,
            "diagnosis_id": diagnosis_id,
            "recommended_action_id": recommended_action_id,
            "retrain_recommended": bool(retrain_recommended),
            "sample_count": int(len(sample_df)),
            "feature_drifts": feature_drifts,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
