"""Asynchronous trigger-based retraining worker exporting verified ONNX candidates."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMlFloatTensorType
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from crystal_ml.data.dataset import TARGET_COL, load_splits
from crystal_ml.fairness.audit import FairnessAuditor
from crystal_ml.pipeline.export_onnx import ONNX_OPSET, PARITY_TOLERANCE, ExportableMLP
from crystal_ml.pipeline.features import transform_to_float32
from crystal_ml.pipeline.train import (
    CreditRiskMLP,
    evaluate_predictions,
    predict_mlp_proba,
    set_seed,
    tune_thresholds,
)
from crystal_ml.serving.model_manager import ModelManager


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _next_candidate_version(model_manager: ModelManager, architecture: str) -> str:
    prefix = "lgbm-v1" if architecture == "lightgbm" else "mlp-v1"
    existing = model_manager.get_registry_snapshot()["models"].keys()
    max_minor = 0
    for ver in existing:
        if ver.startswith(prefix + "."):
            parts = ver[len(prefix) + 1 :].split(".")
            try:
                minor = int(parts[0])
                if minor > max_minor:
                    max_minor = minor
            except ValueError:
                continue
    return f"{prefix}.{max_minor + 1}.0"


def _benchmark_onnx(onnx_path: Path, X_test_f32: np.ndarray) -> dict[str, float]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    sample = np.ascontiguousarray(X_test_f32[:1], dtype=np.float32)
    batch = np.ascontiguousarray(X_test_f32[:500], dtype=np.float32)

    for _ in range(25):
        sess.run(None, {in_name: sample})
    timings = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(None, {in_name: sample})
        timings.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings, dtype=np.float64)

    t_b = time.perf_counter()
    for _ in range(5):
        sess.run(None, {in_name: batch})
    batch_ms = ((time.perf_counter() - t_b) * 1000.0) / 5.0
    throughput = len(batch) / max(batch_ms / 1000.0, 1e-9)

    return {
        "native_p50_ms": 0.0,
        "native_p95_ms": 0.0,
        "native_p99_ms": 0.0,
        "onnx_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "onnx_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "onnx_p99_ms": round(float(np.percentile(arr, 99)), 4),
        "native_batch500_ms": 0.0,
        "onnx_batch500_ms": round(float(batch_ms), 4),
        "onnx_throughput_per_sec": round(float(throughput), 2),
    }


class AsyncRetrainer:
    """Runs background model retraining without blocking the gRPC scoring hot path."""

    def __init__(
        self,
        model_manager: ModelManager,
        fairness_auditor: FairnessAuditor,
        default_fast_mode: bool = False,
    ) -> None:
        self.model_manager = model_manager
        self.fairness_auditor = fairness_auditor
        self.default_fast_mode = default_fast_mode
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="crystal-retrain")
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def trigger_retrain(
        self,
        triggered_by: str,
        reason: str,
        scenario: str = "",
        architecture: str = "lightgbm",
        fast_mode: bool | None = None,
    ) -> dict[str, Any]:
        arch = (architecture or "lightgbm").strip().lower()
        if arch not in ("lightgbm", "mlp_deep_learning"):
            raise ValueError(
                f"Arsitektur retraining tidak didukung: {arch}. Gunakan 'lightgbm' atau 'mlp_deep_learning'."
            )

        job_id = f"retrain-{uuid.uuid4().hex[:10]}"
        champ_ver = self.model_manager.get_health_info()["champion_version"]
        champ_metrics = self.model_manager.get_model_entry(champ_ver)["test_metrics"]
        use_fast = self.default_fast_mode if fast_mode is None else fast_mode

        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "state": "QUEUED",
                "progress_percent": 0,
                "stage_message": "Pekerjaan pelatihan ulang masuk antrean.",
                "candidate_version": "",
                "candidate_metrics": None,
                "champion_metrics": champ_metrics,
                "fairness_gate_passed": False,
                "error_message": "",
                "updated_at": _utc_now_iso(),
            }

        self._executor.submit(
            self._run_job,
            job_id,
            triggered_by or "admin",
            reason or "Pelatihan ulang berbasis pemicu",
            scenario or "normal",
            arch,
            champ_ver,
            use_fast,
        )
        return {
            "job_id": job_id,
            "state": "QUEUED",
            "message": f"Pekerjaan retraining {job_id} ({arch}) dijadwalkan di latar belakang.",
        }

    def get_status(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job retraining tidak ditemukan: {job_id}")
            return dict(self._jobs[job_id])

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(updates)
                self._jobs[job_id]["updated_at"] = _utc_now_iso()

    def _run_job(
        self,
        job_id: str,
        triggered_by: str,
        reason: str,
        scenario: str,
        architecture: str,
        champion_version: str,
        fast_mode: bool,
    ) -> None:
        try:
            self._update_job(
                job_id,
                state="RUNNING",
                progress_percent=10,
                stage_message="Memuat dataset terpisah dan preprocessor baseline.",
            )
            train_df, val_df, test_df = load_splits(self.model_manager.processed_dir)
            y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
            y_val = val_df[TARGET_COL].to_numpy(dtype=np.int64)
            y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

            X_train = transform_to_float32(self.model_manager.preprocessor, train_df)
            X_val = transform_to_float32(self.model_manager.preprocessor, val_df)
            X_test = transform_to_float32(self.model_manager.preprocessor, test_df)
            input_dim = int(X_train.shape[1])

            candidate_version = _next_candidate_version(self.model_manager, architecture)
            seed = 42 + int(uuid.uuid4().int % 100)
            set_seed(seed)

            self._update_job(
                job_id,
                progress_percent=35,
                candidate_version=candidate_version,
                stage_message=f"Melatih kandidat {candidate_version} ({architecture}) untuk skenario {scenario}.",
            )

            sample_weight = None
            if scenario in ("data_drift", "concept_drift"):
                # Emphasize higher-risk recent-like cases gently to simulate adaptation
                pay_risk = np.maximum(train_df["PAY_0"].to_numpy(dtype=np.float64), 0.0)
                sample_weight = 1.0 + 0.15 * np.clip(pay_risk, 0.0, 3.0)

            out_onnx_dir = self.model_manager.models_dir / "candidates"
            out_onnx_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = out_onnx_dir / f"{candidate_version}.onnx"

            if architecture == "lightgbm":
                n_est = 60 if fast_mode else 350
                model = lgb.LGBMClassifier(
                    n_estimators=n_est,
                    learning_rate=0.05 if fast_mode else 0.03,
                    num_leaves=23 if scenario == "concept_drift" else 31,
                    min_child_samples=40,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_alpha=0.5,
                    reg_lambda=1.0,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=1,
                    verbose=-1,
                )
                model.fit(
                    X_train,
                    y_train,
                    sample_weight=sample_weight,
                    eval_set=[(X_val, y_val)],
                    eval_metric="binary_logloss",
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
                val_probs = model.predict_proba(X_val)[:, 1]
                test_probs_native = model.predict_proba(X_test).astype(np.float64)

                self._update_job(
                    job_id,
                    progress_percent=65,
                    stage_message=f"Mengekspor {candidate_version} ke ONNX dan memverifikasi paritas.",
                )
                onnx_model = convert_lightgbm(
                    model,
                    initial_types=[("features", OnnxMlFloatTensorType([None, input_dim]))],
                    target_opset=ONNX_OPSET,
                    zipmap=False,
                )
                onnx.save_model(onnx_model, str(onnx_path))
                onnx.checker.check_model(onnx.load(str(onnx_path)))
                model_name = f"LightGBM Candidate ({candidate_version})"
            else:
                epochs = 4 if fast_mode else 25
                model = CreditRiskMLP(input_dim)
                pos_count = float(y_train.sum())
                neg_count = float(len(y_train) - pos_count)
                class_weights = torch.tensor([1.0, neg_count / max(pos_count, 1.0)], dtype=torch.float32)
                criterion = nn.CrossEntropyLoss(weight=class_weights)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
                loader = DataLoader(ds, batch_size=256, shuffle=True)

                best_pr = -1.0
                best_state = None
                for _ in range(epochs):
                    model.train()
                    for bx, by in loader:
                        optimizer.zero_grad()
                        loss = criterion(model(bx), by)
                        loss.backward()
                        optimizer.step()
                    vp = predict_mlp_proba(model, X_val)[:, 1]
                    pr = float(average_precision_score(y_val, vp))
                    if pr > best_pr:
                        best_pr = pr
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if best_state is not None:
                    model.load_state_dict(best_state)

                val_probs = predict_mlp_proba(model, X_val)[:, 1]
                test_probs_native = predict_mlp_proba(model, X_test).astype(np.float64)

                self._update_job(
                    job_id,
                    progress_percent=65,
                    stage_message=f"Mengekspor {candidate_version} ke ONNX dan memverifikasi paritas.",
                )
                exportable = ExportableMLP(model)
                exportable.eval()
                torch.onnx.export(
                    exportable,
                    torch.zeros((1, input_dim), dtype=torch.float32),
                    str(onnx_path),
                    input_names=["features"],
                    output_names=["probabilities"],
                    dynamic_axes={"features": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
                    opset_version=ONNX_OPSET,
                    dynamo=False,
                )
                onnx.checker.check_model(onnx.load(str(onnx_path)))
                model_name = f"PyTorch MLP Candidate ({candidate_version})"

            # Verify ONNX numerical parity < 1e-5 on full test set
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            onnx_out = np.asarray(sess.run(None, {sess.get_inputs()[0].name: X_test})[-1], dtype=np.float64)
            max_abs_diff = float(np.max(np.abs(test_probs_native - onnx_out)))
            if max_abs_diff >= PARITY_TOLERANCE:
                raise RuntimeError(
                    f"Paritas ONNX gagal untuk {candidate_version}: max_abs_diff={max_abs_diff:.2e}"
                )

            app_t, rej_t = tune_thresholds(y_val, val_probs)
            test_metrics = evaluate_predictions(y_test, onnx_out[:, 1], app_t, rej_t)
            benchmark = _benchmark_onnx(onnx_path, X_test)
            benchmark["onnx_max_abs_diff"] = max_abs_diff
            onnx_info = {
                "onnx_file": onnx_path.name,
                "onnx_size_bytes": int(onnx_path.stat().st_size),
                "test_rows_checked": int(len(X_test)),
                "max_abs_diff": max_abs_diff,
                "passed_parity": True,
            }

            self._update_job(
                job_id,
                progress_percent=85,
                stage_message="Mendaftarkan kandidat dan menjalankan pemeriksaan Fairness Gate.",
            )
            self.model_manager.register_candidate(
                version=candidate_version,
                model_name=model_name,
                architecture=architecture,
                onnx_path=onnx_path,
                test_metrics=test_metrics,
                benchmark=benchmark,
                onnx_info=onnx_info,
                fairness_gate_passed=True,
                set_as_challenger=True,
            )

            fairness_report = self.fairness_auditor.evaluate_fairness(
                model_version=candidate_version,
                compare_with_version=champion_version,
                persist=False,
            )
            gate_passed = bool(fairness_report["fairness_gate_passed"])

            # Persist actual fairness gate status on registered candidate
            with self.model_manager._lock:
                self.model_manager._registry["models"][candidate_version]["fairness_gate_passed"] = gate_passed

            self._update_job(
                job_id,
                state="COMPLETED",
                progress_percent=100,
                stage_message=(
                    f"Kandidat {candidate_version} siap sebagai Challenger "
                    f"(dipicu oleh {triggered_by}). Status Fairness Gate: "
                    f"{'LULUS' if gate_passed else 'DIBLOKIR'}."
                ),
                candidate_version=candidate_version,
                candidate_metrics=test_metrics,
                fairness_gate_passed=gate_passed,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                state="FAILED",
                progress_percent=100,
                stage_message="Pelatihan ulang gagal; model Champion aktif tetap tidak berubah.",
                error_message=str(exc),
            )
