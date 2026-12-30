"""Benchmark Native Python vs ONNX Runtime inference latency and assemble
evaluation_summary.json as the single source of truth for Model Card and docs.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import onnxruntime as ort
import torch

from crystal_ml.data.dataset import DEFAULT_PROCESSED_DIR, load_splits
from crystal_ml.pipeline.features import transform_to_float32
from crystal_ml.pipeline.train import (
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    CreditRiskMLP,
)

WARMUP_ITERS = 100
BENCH_ITERS = 500
BATCH_SIZE = 500


def _measure_single(fn: Callable[[np.ndarray], Any], sample: np.ndarray) -> dict[str, float]:
    for _ in range(WARMUP_ITERS):
        fn(sample)
    timings_ms: list[float] = []
    for _ in range(BENCH_ITERS):
        t0 = time.perf_counter()
        fn(sample)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def _measure_batch(fn: Callable[[np.ndarray], Any], batch: np.ndarray, repeats: int = 20) -> dict[str, float]:
    for _ in range(5):
        fn(batch)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(batch)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / repeats
    throughput = len(batch) / max(elapsed_ms / 1000.0, 1e-9)
    return {
        "batch_500_ms": round(float(elapsed_ms), 4),
        "throughput_req_per_sec": round(float(throughput), 2),
    }


def _make_onnx_runner(onnx_path: Path) -> Callable[[np.ndarray], np.ndarray]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    def _run(x: np.ndarray) -> np.ndarray:
        return sess.run(None, {input_name: x})[-1]

    return _run


def run_benchmark_and_assemble_summary(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    training_metrics = json.loads((reports_dir / "training_metrics.json").read_text(encoding="utf-8"))
    onnx_parity = json.loads((reports_dir / "onnx_parity.json").read_text(encoding="utf-8"))

    _, _, test_df = load_splits(processed_dir)
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    X_test_f32 = transform_to_float32(preprocessor, test_df)

    sample = np.ascontiguousarray(X_test_f32[:1], dtype=np.float32)
    batch = np.ascontiguousarray(X_test_f32[:BATCH_SIZE], dtype=np.float32)

    # Native runners
    lr_model = joblib.load(models_dir / "logistic_regression.joblib")
    lgbm_model = joblib.load(models_dir / "lightgbm.joblib")

    ckpt = torch.load(models_dir / "mlp_deep_learning.pt", map_location="cpu", weights_only=True)
    mlp_base = CreditRiskMLP(ckpt["in_features"])
    mlp_base.load_state_dict(ckpt["state_dict"])
    mlp_base.eval()

    def _mlp_native(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(mlp_base(torch.from_numpy(x)), dim=1).numpy()

    native_runners = {
        "logistic_regression": lambda x: lr_model.predict_proba(x),
        "lightgbm": lambda x: lgbm_model.predict_proba(x),
        "mlp_deep_learning": _mlp_native,
    }

    benchmarks: dict[str, Any] = {}
    print("Menjalankan benchmark Native Python vs ONNX Runtime...")
    for key, native_fn in native_runners.items():
        onnx_path = models_dir / onnx_parity["models"][key]["onnx_file"]
        onnx_fn = _make_onnx_runner(onnx_path)

        nat_single = _measure_single(native_fn, sample)
        onnx_single = _measure_single(onnx_fn, sample)
        nat_batch = _measure_batch(native_fn, batch)
        onnx_batch = _measure_batch(onnx_fn, batch)

        speedup_p95 = nat_single["p95_ms"] / max(onnx_single["p95_ms"], 1e-6)
        benchmarks[key] = {
            "native_p50_ms": nat_single["p50_ms"],
            "native_p95_ms": nat_single["p95_ms"],
            "native_p99_ms": nat_single["p99_ms"],
            "onnx_p50_ms": onnx_single["p50_ms"],
            "onnx_p95_ms": onnx_single["p95_ms"],
            "onnx_p99_ms": onnx_single["p99_ms"],
            "native_batch500_ms": nat_batch["batch_500_ms"],
            "onnx_batch500_ms": onnx_batch["batch_500_ms"],
            "onnx_throughput_per_sec": onnx_batch["throughput_req_per_sec"],
            "p95_speedup_x": round(float(speedup_p95), 2),
            "onnx_max_abs_diff": onnx_parity["models"][key]["max_abs_diff"],
        }
        print(
            f"  [{key}] native_p95={nat_single['p95_ms']:.4f} ms | "
            f"onnx_p95={onnx_single['p95_ms']:.4f} ms ({speedup_p95:.2f}x) | "
            f"onnx_batch500={onnx_batch['batch_500_ms']:.3f} ms | "
            f"throughput={onnx_batch['throughput_req_per_sec']:.0f} req/s"
        )

    # Assemble single source of truth
    merged_models: dict[str, Any] = {}
    for key, model_info in training_metrics["models"].items():
        merged_models[key] = {
            **model_info,
            "onnx": onnx_parity["models"][key],
            "benchmark": benchmarks[key],
        }

    summary = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": "CRYSTAL.AI (Credit Risk Analysis & Scoring Technology)",
        "dataset": training_metrics["dataset"],
        "seed": training_metrics["seed"],
        "target_val_recall": training_metrics["target_val_recall"],
        "champion_key": training_metrics["champion_key"],
        "challenger_key": training_metrics["challenger_key"],
        "benchmark_config": {
            "provider": "CPUExecutionProvider",
            "warmup_iters": WARMUP_ITERS,
            "bench_iters": BENCH_ITERS,
            "batch_size": BATCH_SIZE,
        },
        "models": merged_models,
    }

    summary_path = reports_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"EVALUATION_SUMMARY_SAVED -> {summary_path}")
    return summary


if __name__ == "__main__":
    run_benchmark_and_assemble_summary()
