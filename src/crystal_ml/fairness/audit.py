"""Fairness auditing (Equal Opportunity), proxy feature correlation analysis,
and automated Fairness Gate for model promotion decisions.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crystal_ml.data.dataset import TARGET_COL, load_splits
from crystal_ml.pipeline.features import FEATURE_LABELS_ID, add_engineered_features
from crystal_ml.serving.model_manager import ModelManager

SEX_LABELS = {1: "Laki-laki", 2: "Perempuan"}
EDUCATION_LABELS = {1: "Pascasarjana", 2: "Sarjana", 3: "SMA", 4: "Lainnya"}
MARRIAGE_LABELS = {1: "Menikah", 2: "Lajang", 3: "Lainnya"}

MIN_GROUP_SAMPLES = 50
MIN_GROUP_POSITIVES = 15
DEFAULT_MAX_EO_GAP = 0.15
DEFAULT_MAX_RECALL_DROP = 0.05

PROXY_FINANCIAL_FEATURES = [
    "LIMIT_BAL",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_0",
    "PAY_2",
    "UTIL_RATIO_1",
    "UTIL_RATIO_MEAN_6M",
    "PAY_DELAY_MEAN",
    "PAY_DELAY_MAX",
    "PAY_DELAY_COUNT",
    "PAY_TO_BILL_RATIO_1",
    "PAY_TO_BILL_RATIO_6M",
    "BILL_GROWTH_RATIO",
]


def _age_group_series(ages: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(ages < 30, "< 30 Tahun", np.where(ages <= 45, "30-45 Tahun", "> 45 Tahun")),
        index=ages.index,
    )


def _compute_group_metrics(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[list[dict[str, Any]], float, dict[tuple[str, str], float]]:
    enriched = test_df.copy()
    enriched["AGE_GROUP"] = _age_group_series(enriched["AGE"])

    attribute_specs: list[tuple[str, dict[int, str] | None]] = [
        ("SEX", SEX_LABELS),
        ("EDUCATION", EDUCATION_LABELS),
        ("MARRIAGE", MARRIAGE_LABELS),
        ("AGE_GROUP", None),
    ]

    metrics_out: list[dict[str, Any]] = []
    tpr_lookup: dict[tuple[str, str], float] = {}
    max_eo_gap = 0.0

    for attr, label_map in attribute_specs:
        col_values = enriched[attr]
        attr_rows: list[dict[str, Any]] = []

        if label_map is not None:
            unique_keys = [k for k in label_map.keys() if (col_values == k).any()]
        else:
            unique_keys = ["< 30 Tahun", "30-45 Tahun", "> 45 Tahun"]

        eligible_tprs: list[float] = []
        for raw_key in unique_keys:
            mask = (col_values == raw_key).to_numpy()
            if mask.sum() == 0:
                continue
            label = label_map[raw_key] if label_map is not None else str(raw_key)
            yt = y_true[mask]
            yp = y_pred[mask]
            pos = int((yt == 1).sum())
            neg = int((yt == 0).sum())
            tp = int(((yt == 1) & (yp == 1)).sum())
            fp = int(((yt == 0) & (yp == 1)).sum())

            tpr = tp / pos if pos > 0 else 0.0
            fpr = fp / neg if neg > 0 else 0.0
            sel_rate = float(yp.mean())
            pos_rate = float(yt.mean())

            eligible = (int(mask.sum()) >= MIN_GROUP_SAMPLES) and (pos >= MIN_GROUP_POSITIVES)
            if eligible:
                eligible_tprs.append(tpr)
                tpr_lookup[(attr, label)] = tpr

            attr_rows.append(
                {
                    "attribute": attr,
                    "group_label": label,
                    "sample_count": int(mask.sum()),
                    "positive_count": pos,
                    "positive_label_rate": round(pos_rate, 6),
                    "selection_rate": round(sel_rate, 6),
                    "true_positive_rate": round(float(tpr), 6),
                    "false_positive_rate": round(float(fpr), 6),
                    "eligible": eligible,
                }
            )

        ref_tpr = max(eligible_tprs) if eligible_tprs else 0.0
        for row in attr_rows:
            gap = abs(ref_tpr - row["true_positive_rate"]) if row["eligible"] else 0.0
            row["equal_opportunity_gap"] = round(float(gap), 6)
            row["meets_threshold"] = bool((not row["eligible"]) or (gap <= DEFAULT_MAX_EO_GAP))
            if row["eligible"] and gap > max_eo_gap:
                max_eo_gap = gap
            metrics_out.append(
                {
                    "attribute": row["attribute"],
                    "group_label": row["group_label"],
                    "sample_count": row["sample_count"],
                    "positive_label_rate": row["positive_label_rate"],
                    "selection_rate": row["selection_rate"],
                    "true_positive_rate": row["true_positive_rate"],
                    "false_positive_rate": row["false_positive_rate"],
                    "equal_opportunity_gap": row["equal_opportunity_gap"],
                    "meets_threshold": row["meets_threshold"],
                }
            )

    return metrics_out, float(max_eo_gap), tpr_lookup


def _compute_proxy_correlations(test_df: pd.DataFrame, top_n: int = 12) -> list[dict[str, Any]]:
    enriched = add_engineered_features(test_df)
    sensitive_cols = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

    pairs: list[dict[str, Any]] = []
    for s_col in sensitive_cols:
        s_vals = enriched[s_col].to_numpy(dtype=np.float64)
        if np.std(s_vals) == 0:
            continue
        for f_col in PROXY_FINANCIAL_FEATURES:
            f_vals = enriched[f_col].to_numpy(dtype=np.float64)
            if np.std(f_vals) == 0:
                continue
            corr = float(np.corrcoef(s_vals, f_vals)[0, 1])
            if not np.isfinite(corr):
                continue
            abs_c = abs(corr)
            if abs_c >= 0.30:
                risk = "HIGH"
            elif abs_c >= 0.15:
                risk = "MEDIUM"
            else:
                risk = "LOW"
            pairs.append(
                {
                    "sensitive_attribute": s_col,
                    "feature_name": f_col,
                    "feature_label_id": FEATURE_LABELS_ID.get(f_col, f_col),
                    "correlation": round(corr, 6),
                    "abs_correlation": abs_c,
                    "risk_level": risk,
                }
            )

    pairs.sort(key=lambda item: item["abs_correlation"], reverse=True)
    result = []
    for p in pairs[:top_n]:
        p.pop("abs_correlation", None)
        result.append(p)
    return result


class FairnessAuditor:
    """Evaluates Equal Opportunity, proxy correlations, and Fairness Gate status."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        _, _, self.test_df = load_splits(model_manager.processed_dir)
        self.X_test_f32 = model_manager.features_to_matrix(self.test_df.to_dict(orient="records"))
        self.y_test = self.test_df[TARGET_COL].to_numpy(dtype=np.int64)
        self.proxy_correlations = _compute_proxy_correlations(self.test_df, top_n=12)

    def evaluate_fairness(
        self,
        model_version: str | None = None,
        compare_with_version: str | None = None,
        max_eo_gap: float = DEFAULT_MAX_EO_GAP,
        max_recall_drop: float = DEFAULT_MAX_RECALL_DROP,
        persist: bool = True,
    ) -> dict[str, Any]:
        probs, resolved_version, _ = self._score_test(model_version)
        entry = self.model_manager.get_model_entry(resolved_version)
        reject_thr = float(entry["reject_threshold"])
        preds = (probs >= reject_thr).astype(np.int64)

        pos_total = int((self.y_test == 1).sum())
        tp_total = int(((self.y_test == 1) & (preds == 1)).sum())
        overall_recall = tp_total / pos_total if pos_total > 0 else 0.0

        group_metrics, max_eo_gap_actual, cand_tprs = _compute_group_metrics(
            self.test_df, self.y_test, preds
        )

        max_subgroup_drop = 0.0
        worst_drop_label = ""
        if compare_with_version:
            cmp_probs, cmp_version, _ = self._score_test(compare_with_version)
            cmp_entry = self.model_manager.get_model_entry(cmp_version)
            cmp_preds = (cmp_probs >= float(cmp_entry["reject_threshold"])).astype(np.int64)
            _, _, champ_tprs = _compute_group_metrics(self.test_df, self.y_test, cmp_preds)
            for key, champ_tpr in champ_tprs.items():
                cand_tpr = cand_tprs.get(key, champ_tpr)
                drop = champ_tpr - cand_tpr
                if drop > max_subgroup_drop:
                    max_subgroup_drop = drop
                    worst_drop_label = f"{key[0]}={key[1]}"

        gate_reasons: list[str] = []
        eo_ok = max_eo_gap_actual <= max_eo_gap
        drop_ok = max_subgroup_drop <= max_recall_drop
        passed = eo_ok and drop_ok

        if not eo_ok:
            gate_reasons.append(
                f"Selisih Equal Opportunity maksimum {max_eo_gap_actual:.4f} melebihi batas {max_eo_gap:.2f}."
            )
        if not drop_ok:
            gate_reasons.append(
                f"Penurunan recall subkelompok ({worst_drop_label}) sebesar {max_subgroup_drop:.4f} "
                f"melebihi batas toleransi {max_recall_drop:.2f}."
            )
        if passed:
            gate_reason_id = (
                f"Lulus Fairness Gate: selisih Equal Opportunity maksimum {max_eo_gap_actual:.4f} "
                f"(batas {max_eo_gap:.2f}) dan penurunan recall subkelompok maksimum "
                f"{max_subgroup_drop:.4f} (batas {max_recall_drop:.2f})."
            )
        else:
            gate_reason_id = "Gagal Fairness Gate: " + " ".join(gate_reasons)

        report = {
            "model_version": resolved_version,
            "overall_recall": round(float(overall_recall), 6),
            "max_equal_opportunity_gap": round(float(max_eo_gap_actual), 6),
            "max_subgroup_recall_drop": round(float(max_subgroup_drop), 6),
            "fairness_gate_passed": bool(passed),
            "gate_reason_id": gate_reason_id,
            "group_metrics": group_metrics,
            "proxy_correlations": self.proxy_correlations,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }

        if persist:
            out_path = Path(self.model_manager.reports_dir) / "fairness_audit.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            os.replace(tmp_path, out_path)

        return report

    def _score_test(self, model_version: str | None) -> tuple[np.ndarray, str, str]:
        probs, ver, lane, _ = self.model_manager.predict_proba_matrix(
            self.X_test_f32, model_version=model_version, model_lane="champion"
        )
        return probs, ver, lane


if __name__ == "__main__":
    mgr = ModelManager()
    auditor = FairnessAuditor(mgr)
    champ = mgr.get_health_info()["champion_version"]
    chall = mgr.get_health_info()["challenger_version"]
    rep = auditor.evaluate_fairness(model_version=champ, compare_with_version=chall, persist=True)
    print(f"FAIRNESS_AUDIT_SAVED | model={rep['model_version']} | passed={rep['fairness_gate_passed']}")
    print(f"  {rep['gate_reason_id']}")
