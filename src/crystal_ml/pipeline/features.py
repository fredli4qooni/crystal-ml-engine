"""Financial feature engineering and leak-free preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from crystal_ml.data.dataset import CANONICAL_FEATURES

CATEGORICAL_FEATURES: list[str] = ["SEX", "EDUCATION", "MARRIAGE"]

RAW_NUMERIC_FEATURES: list[str] = [
    col for col in CANONICAL_FEATURES if col not in CATEGORICAL_FEATURES
]

ENGINEERED_FEATURES: list[str] = [
    "UTIL_RATIO_1",
    "UTIL_RATIO_MEAN_6M",
    "PAY_DELAY_MEAN",
    "PAY_DELAY_MAX",
    "PAY_DELAY_COUNT",
    "PAY_DELAY_TREND",
    "PAY_TO_BILL_RATIO_1",
    "PAY_TO_BILL_RATIO_6M",
    "BILL_GROWTH_RATIO",
]

NUMERIC_FEATURES: list[str] = [*RAW_NUMERIC_FEATURES, *ENGINEERED_FEATURES]

PAY_COLS: list[str] = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS: list[str] = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS: list[str] = [f"PAY_AMT{i}" for i in range(1, 7)]


FEATURE_LABELS_ID: dict[str, str] = {
    "LIMIT_BAL": "Limit Kredit",
    "SEX": "Jenis Kelamin",
    "EDUCATION": "Tingkat Pendidikan",
    "MARRIAGE": "Status Pernikahan",
    "AGE": "Usia Pemohon",
    "PAY_0": "Status Bayar Bulan ke-1 (Terbaru)",
    "PAY_2": "Status Bayar Bulan ke-2",
    "PAY_3": "Status Bayar Bulan ke-3",
    "PAY_4": "Status Bayar Bulan ke-4",
    "PAY_5": "Status Bayar Bulan ke-5",
    "PAY_6": "Status Bayar Bulan ke-6",
    "BILL_AMT1": "Tagihan Bulan ke-1",
    "BILL_AMT2": "Tagihan Bulan ke-2",
    "BILL_AMT3": "Tagihan Bulan ke-3",
    "BILL_AMT4": "Tagihan Bulan ke-4",
    "BILL_AMT5": "Tagihan Bulan ke-5",
    "BILL_AMT6": "Tagihan Bulan ke-6",
    "PAY_AMT1": "Pembayaran Bulan ke-1",
    "PAY_AMT2": "Pembayaran Bulan ke-2",
    "PAY_AMT3": "Pembayaran Bulan ke-3",
    "PAY_AMT4": "Pembayaran Bulan ke-4",
    "PAY_AMT5": "Pembayaran Bulan ke-5",
    "PAY_AMT6": "Pembayaran Bulan ke-6",
    "UTIL_RATIO_1": "Rasio Utilisasi Kredit Terbaru",
    "UTIL_RATIO_MEAN_6M": "Rata-rata Rasio Utilisasi 6 Bulan",
    "PAY_DELAY_MEAN": "Rata-rata Keterlambatan 6 Bulan",
    "PAY_DELAY_MAX": "Keterlambatan Tertinggi 6 Bulan",
    "PAY_DELAY_COUNT": "Jumlah Bulan Menunggak",
    "PAY_DELAY_TREND": "Tren Keterlambatan Terbaru",
    "PAY_TO_BILL_RATIO_1": "Rasio Bayar terhadap Tagihan Terbaru",
    "PAY_TO_BILL_RATIO_6M": "Rasio Total Bayar terhadap Tagihan 6 Bulan",
    "BILL_GROWTH_RATIO": "Rasio Pertumbuhan Tagihan terhadap Limit",
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-specific credit risk features without target leakage."""
    out = df[CANONICAL_FEATURES].copy()

    # Normalize undocumented category codes safely at inference time too
    out["EDUCATION"] = out["EDUCATION"].round().astype(np.int64).replace({0: 4, 5: 4, 6: 4})
    out["MARRIAGE"] = out["MARRIAGE"].round().astype(np.int64).replace({0: 3})
    out["SEX"] = out["SEX"].round().astype(np.int64)

    limit_safe = np.maximum(out["LIMIT_BAL"].to_numpy(dtype=np.float64), 1.0)
    bill_matrix = out[BILL_COLS].to_numpy(dtype=np.float64)
    pay_status_matrix = out[PAY_COLS].to_numpy(dtype=np.float64)
    pay_amt_matrix = out[PAY_AMT_COLS].to_numpy(dtype=np.float64)

    out["UTIL_RATIO_1"] = np.clip(bill_matrix[:, 0] / limit_safe, -1.0, 5.0)
    out["UTIL_RATIO_MEAN_6M"] = np.clip(bill_matrix.mean(axis=1) / limit_safe, -1.0, 5.0)

    out["PAY_DELAY_MEAN"] = pay_status_matrix.mean(axis=1)
    out["PAY_DELAY_MAX"] = pay_status_matrix.max(axis=1)
    out["PAY_DELAY_COUNT"] = (pay_status_matrix > 0).sum(axis=1).astype(np.float64)
    out["PAY_DELAY_TREND"] = pay_status_matrix[:, 0] - pay_status_matrix[:, 3:6].mean(axis=1)

    abs_bill_1 = np.maximum(np.abs(bill_matrix[:, 0]), 1.0)
    out["PAY_TO_BILL_RATIO_1"] = np.clip(pay_amt_matrix[:, 0] / abs_bill_1, 0.0, 5.0)

    pos_bill_sum = np.maximum(np.maximum(bill_matrix, 0.0).sum(axis=1), 1.0)
    out["PAY_TO_BILL_RATIO_6M"] = np.clip(pay_amt_matrix.sum(axis=1) / pos_bill_sum, 0.0, 5.0)

    out["BILL_GROWTH_RATIO"] = np.clip((bill_matrix[:, 0] - bill_matrix[:, 5]) / limit_safe, -5.0, 5.0)

    return out


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline. Always fit ONLY on the training split."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[[1, 2], [1, 2, 3, 4], [1, 2, 3]],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def transform_to_float32(preprocessor: ColumnTransformer, df: pd.DataFrame) -> np.ndarray:
    """Engineer features and transform to contiguous float32 matrix [N, D]."""
    enriched = add_engineered_features(df)
    matrix = preprocessor.transform(enriched)
    return np.ascontiguousarray(matrix, dtype=np.float32)
