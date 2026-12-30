"""Acquisition, validation, cleaning, splitting, and baseline stats for the
UCI Default of Credit Card Clients dataset (OpenML ID 42477, 30,000 rows).
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

EXPECTED_ROWS = 30_000
OPENML_DATA_ID = 42477
UCI_FALLBACK_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)

CANONICAL_FEATURES: list[str] = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

TARGET_COL = "DEFAULT"
CANONICAL_COLUMNS: list[str] = [*CANONICAL_FEATURES, TARGET_COL]

ML_ENGINE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR = ML_ENGINE_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = ML_ENGINE_ROOT / "data" / "processed"
DEFAULT_BASELINE_PATH = ML_ENGINE_ROOT / "artifacts" / "reports" / "baseline_stats.json"


def _normalize_dataframe(raw_df: pd.DataFrame, target_series: pd.Series | None = None) -> pd.DataFrame:
    df = raw_df.copy()
    col_map: dict[str, str] = {}

    lower_cols = {str(c).strip().lower(): c for c in df.columns}

    # Drop ID column if present
    if "id" in lower_cols:
        df = df.drop(columns=[lower_cols["id"]])
        lower_cols = {str(c).strip().lower(): c for c in df.columns}

    # Case 1: OpenML uses x1..x23
    x_keys = [f"x{i}" for i in range(1, 24)]
    if all(k in lower_cols for k in x_keys):
        for idx, canonical in enumerate(CANONICAL_FEATURES, start=1):
            col_map[lower_cols[f"x{idx}"]] = canonical
    else:
        # Case 2: Original UCI column names (PAY_0 or PAY_1)
        for canonical in CANONICAL_FEATURES:
            key = canonical.lower()
            if key in lower_cols:
                col_map[lower_cols[key]] = canonical
            elif canonical == "PAY_0" and "pay_1" in lower_cols:
                col_map[lower_cols["pay_1"]] = "PAY_0"
            elif canonical == "PAY_0" and "pay_0" in lower_cols:
                col_map[lower_cols["pay_0"]] = "PAY_0"

    if len(col_map) != len(CANONICAL_FEATURES):
        raise ValueError(
            f"Kolom dataset tidak sesuai skema UCI. Ditemukan {len(col_map)} dari {len(CANONICAL_FEATURES)} kolom. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    out = df.rename(columns=col_map)[CANONICAL_FEATURES].copy()

    if target_series is None:
        target_candidates = [
            "default",
            "default.payment.next.month",
            "default payment next month",
            "y",
            "class",
        ]
        found_target = None
        for cand in target_candidates:
            if cand in lower_cols:
                found_target = lower_cols[cand]
                break
        if found_target is None:
            raise ValueError(f"Kolom target tidak ditemukan. Kolom tersedia: {list(df.columns)}")
        target_series = df[found_target]

    for col in CANONICAL_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="raise").astype(np.float64)

    int_cols = ["SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    for col in int_cols:
        out[col] = out[col].round().astype(np.int64)

    y = pd.to_numeric(target_series.astype(str).str.strip(), errors="raise").astype(np.int64)
    out[TARGET_COL] = y.to_numpy()

    return out


def validate_schema(df: pd.DataFrame) -> None:
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Jumlah baris harus tepat {EXPECTED_ROWS}, ditemukan {len(df)}")
    if list(df.columns) != CANONICAL_COLUMNS:
        raise ValueError(f"Urutan/nama kolom tidak sesuai: {list(df.columns)}")
    if df.isna().any().any():
        missing = df.isna().sum()
        raise ValueError(f"Ditemukan nilai kosong (NaN): {missing[missing > 0].to_dict()}")
    numeric_vals = df[CANONICAL_FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_vals).all():
        raise ValueError("Ditemukan nilai non-finite (inf/-inf) pada fitur")
    unique_targets = set(df[TARGET_COL].unique().tolist())
    if unique_targets != {0, 1}:
        raise ValueError(f"Target harus biner {{0, 1}}, ditemukan {unique_targets}")


def _download_from_openml() -> pd.DataFrame:
    bunch = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True, parser="auto")
    return _normalize_dataframe(bunch.data, bunch.target)


def _download_from_uci_mirror() -> pd.DataFrame:
    req = urllib.request.Request(
        UCI_FALLBACK_URL,
        headers={"User-Agent": "CRYSTAL.AI-DataLoader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        xls_names = [n for n in zf.namelist() if n.lower().endswith(".xls")]
        if not xls_names:
            raise ValueError(f"Berkas .xls tidak ditemukan di dalam arsip UCI: {zf.namelist()}")
        with zf.open(xls_names[0]) as xls_file:
            raw_df = pd.read_excel(io.BytesIO(xls_file.read()), header=1)
    return _normalize_dataframe(raw_df)


def load_or_download_uci_dataset(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / "uci_credit_default.csv"

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        validate_schema(df)
        return df

    errors: list[str] = []
    df: pd.DataFrame | None = None

    try:
        print(f"Mengunduh dataset UCI dari OpenML (ID {OPENML_DATA_ID})...")
        df = _download_from_openml()
    except Exception as exc:
        errors.append(f"OpenML gagal: {exc}")
        print(f"OpenML gagal ({exc}). Beralih ke mirror resmi UCI...")

    if df is None:
        try:
            df = _download_from_uci_mirror()
        except Exception as exc:
            errors.append(f"UCI mirror gagal: {exc}")
            raise RuntimeError("Gagal mengunduh dataset UCI: " + " | ".join(errors)) from exc

    validate_schema(df)
    df.to_csv(cache_path, index=False)
    print(f"Dataset tervalidasi ({len(df)} baris) disimpan di {cache_path}")
    return df


def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize undocumented category codes in UCI credit dataset."""
    cleaned = df.copy()
    cleaned["EDUCATION"] = cleaned["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).astype(np.int64)
    cleaned["MARRIAGE"] = cleaned["MARRIAGE"].replace({0: 3}).astype(np.int64)
    return cleaned


def create_stratified_splits(
    df: pd.DataFrame,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic stratified split: Train 70% (21,000), Val 15% (4,500), Test 15% (4,500)."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    df_with_id = df.copy()
    if "ROW_ID" not in df_with_id.columns:
        df_with_id.insert(0, "ROW_ID", np.arange(len(df_with_id), dtype=np.int64))

    train_df, temp_df = train_test_split(
        df_with_id,
        test_size=0.30,
        stratify=df_with_id[TARGET_COL],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df[TARGET_COL],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    return train_df, val_df, test_df


def load_splits(processed_dir: Path = DEFAULT_PROCESSED_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_csv(processed_dir / "train.csv"),
        pd.read_csv(processed_dir / "val.csv"),
        pd.read_csv(processed_dir / "test.csv"),
    )


def compute_and_save_baseline_stats(
    train_df: pd.DataFrame,
    output_path: Path = DEFAULT_BASELINE_PATH,
    num_bins: int = 10,
) -> dict:
    """Compute quantile bin edges and baseline distributions from train_df for PSI monitoring."""
    from crystal_ml.pipeline.features import ENGINEERED_FEATURES, add_engineered_features

    enriched = add_engineered_features(train_df[CANONICAL_FEATURES])
    monitored_cols = [*CANONICAL_FEATURES, *ENGINEERED_FEATURES]

    features_stats: dict[str, dict] = {}
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)

    for col in monitored_cols:
        values = enriched[col].to_numpy(dtype=np.float64)
        edges = np.quantile(values, quantiles)
        unique_edges = np.unique(edges)

        if len(unique_edges) < 3:
            # Discrete feature with very few unique values
            uniq_vals, counts = np.unique(values, return_counts=True)
            props = (counts / len(values)).tolist()
            features_stats[col] = {
                "type": "discrete",
                "values": uniq_vals.tolist(),
                "proportions": [round(float(p), 6) for p in props],
                "mean": round(float(np.mean(values)), 6),
                "std": round(float(np.std(values)), 6),
                "min": round(float(np.min(values)), 6),
                "max": round(float(np.max(values)), 6),
            }
        else:
            # Expand outer edges slightly for open-ended PSI binning
            bin_edges = unique_edges.copy()
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            counts, _ = np.histogram(values, bins=bin_edges)
            props = np.clip(counts / len(values), 1e-6, 1.0)
            props = props / props.sum()
            features_stats[col] = {
                "type": "continuous",
                "bin_edges": [None if not np.isfinite(e) else round(float(e), 6) for e in bin_edges],
                "proportions": [round(float(p), 6) for p in props.tolist()],
                "mean": round(float(np.mean(values)), 6),
                "std": round(float(np.std(values)), 6),
                "min": round(float(np.min(values)), 6),
                "max": round(float(np.max(values)), 6),
            }

    payload = {
        "dataset_name": "UCI Default of Credit Card Clients (OpenML ID 42477)",
        "source_split": "train",
        "sample_count": int(len(train_df)),
        "positive_rate": round(float(train_df[TARGET_COL].mean()), 6),
        "features": features_stats,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    raw_df = load_or_download_uci_dataset()
    cleaned_df = clean_categories(raw_df)
    train_df, val_df, test_df = create_stratified_splits(cleaned_df)
    baseline = compute_and_save_baseline_stats(train_df)

    print("DATASET_READY")
    print(f"  Total : {len(cleaned_df)} | Positive rate: {cleaned_df[TARGET_COL].mean():.4f}")
    print(f"  Train : {len(train_df)} | Positive rate: {train_df[TARGET_COL].mean():.4f}")
    print(f"  Val   : {len(val_df)} | Positive rate: {val_df[TARGET_COL].mean():.4f}")
    print(f"  Test  : {len(test_df)} | Positive rate: {test_df[TARGET_COL].mean():.4f}")
    print(f"  Baseline stats saved ({len(baseline['features'])} features) -> {DEFAULT_BASELINE_PATH}")


if __name__ == "__main__":
    main()
