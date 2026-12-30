"""Thread-safe ONNX Runtime model manager with persistent hot-swap registry."""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from crystal_ml.data.dataset import CANONICAL_FEATURES, DEFAULT_PROCESSED_DIR
from crystal_ml.pipeline.features import transform_to_float32
from crystal_ml.pipeline.train import DEFAULT_MODELS_DIR, DEFAULT_REPORTS_DIR


def _portable_basename(raw_path: str) -> str:
    return raw_path.replace("\\", "/").rsplit("/", 1)[-1]


def _resolve_model_file(models_dir: Path, entry: dict[str, Any]) -> Path:
    raw = str(entry.get("onnx_path", ""))
    onnx_file = str(entry.get("onnx", {}).get("onnx_file", "") or _portable_basename(raw))
    candidates = [models_dir / onnx_file] if onnx_file else []
    if raw:
        candidates.append(Path(raw))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else models_dir / raw


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def proto_features_to_dict(proto_features: Any) -> dict[str, Any]:
    """Convert a CreditFeatures protobuf message into canonical UCI dict."""
    return {
        "LIMIT_BAL": float(proto_features.limit_bal),
        "SEX": int(proto_features.sex),
        "EDUCATION": int(proto_features.education),
        "MARRIAGE": int(proto_features.marriage),
        "AGE": int(proto_features.age),
        "PAY_0": int(proto_features.pay_0),
        "PAY_2": int(proto_features.pay_2),
        "PAY_3": int(proto_features.pay_3),
        "PAY_4": int(proto_features.pay_4),
        "PAY_5": int(proto_features.pay_5),
        "PAY_6": int(proto_features.pay_6),
        "BILL_AMT1": float(proto_features.bill_amt1),
        "BILL_AMT2": float(proto_features.bill_amt2),
        "BILL_AMT3": float(proto_features.bill_amt3),
        "BILL_AMT4": float(proto_features.bill_amt4),
        "BILL_AMT5": float(proto_features.bill_amt5),
        "BILL_AMT6": float(proto_features.bill_amt6),
        "PAY_AMT1": float(proto_features.pay_amt1),
        "PAY_AMT2": float(proto_features.pay_amt2),
        "PAY_AMT3": float(proto_features.pay_amt3),
        "PAY_AMT4": float(proto_features.pay_amt4),
        "PAY_AMT5": float(proto_features.pay_amt5),
        "PAY_AMT6": float(proto_features.pay_amt6),
    }


def classify_risk_tier(prob: float, approve_thr: float, reject_thr: float) -> str:
    if prob < approve_thr:
        return "APPROVE"
    if prob < reject_thr:
        return "MANUAL_REVIEW"
    return "REJECT"


def create_onnx_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3  # Suppress benign onnxmltools static label shape warnings
    sess = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    # Warm-up inference for consistent p95 latency
    input_meta = sess.get_inputs()[0]
    dim = input_meta.shape[1] if len(input_meta.shape) > 1 and isinstance(input_meta.shape[1], int) else 38
    dummy = np.zeros((1, dim), dtype=np.float32)
    sess.run(None, {input_meta.name: dummy})
    return sess


class ModelManager:
    """Manages pre-warmed ONNX Runtime sessions and persistent model registry state."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.reports_dir = Path(reports_dir)
        self.processed_dir = Path(processed_dir)
        self.registry_path = self.reports_dir / "registry_state.json"
        self.summary_path = self.reports_dir / "evaluation_summary.json"
        self._lock = threading.RLock()
        self.uptime_started_at = _utc_now_iso()

        self.preprocessor = joblib.load(self.models_dir / "preprocessor.joblib")
        self.feature_metadata = json.loads(
            (self.models_dir / "feature_metadata.json").read_text(encoding="utf-8")
        )
        self.evaluation_summary = json.loads(self.summary_path.read_text(encoding="utf-8"))

        self._registry: dict[str, Any] = {}
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._load_or_init_registry()

    def _load_or_init_registry(self) -> None:
        with self._lock:
            if self.registry_path.exists():
                self._registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
            else:
                models_map: dict[str, dict[str, Any]] = {}
                champion_version = ""
                challenger_version = ""
                for key, info in self.evaluation_summary["models"].items():
                    version = info["model_version"]
                    role = info["role"]
                    tm = info["test_metrics"]
                    onnx_file = info["onnx"]["onnx_file"]
                    models_map[version] = {
                        "model_version": version,
                        "model_key": key,
                        "model_name": info["model_name"],
                        "architecture": info["architecture"],
                        "role": role,
                        "onnx_path": onnx_file,
                        "approve_threshold": float(tm["approve_threshold"]),
                        "reject_threshold": float(tm["reject_threshold"]),
                        "test_metrics": tm,
                        "benchmark": info["benchmark"],
                        "onnx": info["onnx"],
                        "fairness_gate_passed": True,
                        "registered_at": self.evaluation_summary["generated_at"],
                    }
                    if role == "champion":
                        champion_version = version
                    elif role == "challenger":
                        challenger_version = version

                self._registry = {
                    "schema_version": "1.0.0",
                    "updated_at": _utc_now_iso(),
                    "champion_version": champion_version,
                    "challenger_version": challenger_version,
                    "previous_champion": "",
                    "history": [],
                    "models": models_map,
                }
                _atomic_write_json(self.registry_path, self._registry)

            # Pre-warm ONNX sessions for all registered models whose files exist
            for version, entry in self._registry["models"].items():
                path = _resolve_model_file(self.models_dir, entry)
                if path.exists():
                    entry["onnx_path"] = path.name if path.parent.resolve() == self.models_dir.resolve() else str(path.resolve())
                    self._sessions[version] = create_onnx_session(path)

    def get_health_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "SERVING",
                "champion_version": self._registry["champion_version"],
                "challenger_version": self._registry["challenger_version"],
                "loaded_models": sorted(self._sessions.keys()),
                "uptime_started_at": self.uptime_started_at,
            }

    def get_registry_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._registry))

    def get_model_entry(self, version: str) -> dict[str, Any]:
        with self._lock:
            if version not in self._registry["models"]:
                raise KeyError(f"Versi model tidak ditemukan di registry: {version}")
            return json.loads(json.dumps(self._registry["models"][version]))

    def resolve_version(self, model_version: str | None = None, model_lane: str = "champion") -> tuple[str, str]:
        with self._lock:
            if model_version:
                if model_version not in self._registry["models"]:
                    raise KeyError(f"Versi model tidak ditemukan: {model_version}")
                role = self._registry["models"][model_version]["role"]
                return model_version, role

            lane = (model_lane or "champion").strip().lower()
            if lane == "challenger" and self._registry.get("challenger_version"):
                return self._registry["challenger_version"], "challenger"
            if lane == "baseline":
                for ver, entry in self._registry["models"].items():
                    if entry.get("architecture") == "logistic_regression":
                        return ver, "baseline"
            return self._registry["champion_version"], "champion"

    def get_onnx_session(self, version: str) -> ort.InferenceSession:
        with self._lock:
            if version not in self._sessions:
                entry = self._registry["models"].get(version)
                if not entry:
                    raise KeyError(f"Versi model tidak ditemukan: {version}")
                onnx_path = _resolve_model_file(self.models_dir, entry)
                if not onnx_path.exists():
                    raise FileNotFoundError(f"Berkas ONNX tidak ditemukan: {onnx_path}")
                self._sessions[version] = create_onnx_session(onnx_path)
            return self._sessions[version]

    def features_to_matrix(self, features_list: list[dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(features_list, columns=CANONICAL_FEATURES)
        return transform_to_float32(self.preprocessor, df)

    def predict_proba_matrix(
        self,
        X_f32: np.ndarray,
        model_version: str | None = None,
        model_lane: str = "champion",
    ) -> tuple[np.ndarray, str, str, float]:
        with self._lock:
            resolved_version, resolved_lane = self.resolve_version(model_version, model_lane)
            sess = self.get_onnx_session(resolved_version)
            input_name = sess.get_inputs()[0].name

        t0 = time.perf_counter()
        outputs = sess.run(None, {input_name: np.ascontiguousarray(X_f32, dtype=np.float32)})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        probs_all = np.asarray(outputs[-1], dtype=np.float64)
        if probs_all.ndim != 2 or probs_all.shape[1] != 2:
            raise ValueError(f"Output ONNX untuk {resolved_version} tidak berbentuk [N, 2]: {probs_all.shape}")
        return probs_all[:, 1], resolved_version, resolved_lane, latency_ms

    def score_single(self, features: dict[str, Any], model_lane: str = "champion") -> dict[str, Any]:
        X_f32 = self.features_to_matrix([features])
        probs, version, lane, latency_ms = self.predict_proba_matrix(X_f32, model_lane=model_lane)
        entry = self.get_model_entry(version)
        prob = float(probs[0])
        app_t = float(entry["approve_threshold"])
        rej_t = float(entry["reject_threshold"])
        return {
            "model_version": version,
            "model_lane": lane,
            "architecture": entry["architecture"],
            "default_probability": prob,
            "risk_tier": classify_risk_tier(prob, app_t, rej_t),
            "inference_latency_ms": float(latency_ms),
            "approve_threshold": app_t,
            "reject_threshold": rej_t,
            "features_matrix": X_f32,
        }

    def score_batch(self, features_list: list[dict[str, Any]], model_lane: str = "champion") -> dict[str, Any]:
        if not features_list:
            raise ValueError("Daftar item BatchScore tidak boleh kosong")
        t_total = time.perf_counter()
        X_f32 = self.features_to_matrix(features_list)
        probs, version, lane, infer_ms = self.predict_proba_matrix(X_f32, model_lane=model_lane)
        total_ms = (time.perf_counter() - t_total) * 1000.0
        entry = self.get_model_entry(version)
        app_t = float(entry["approve_threshold"])
        rej_t = float(entry["reject_threshold"])

        per_item_ms = infer_ms / max(len(features_list), 1)
        results = [
            {
                "model_version": version,
                "model_lane": lane,
                "default_probability": float(p),
                "risk_tier": classify_risk_tier(float(p), app_t, rej_t),
                "inference_latency_ms": float(per_item_ms),
                "approve_threshold": app_t,
                "reject_threshold": rej_t,
            }
            for p in probs
        ]
        throughput = len(features_list) / max(total_ms / 1000.0, 1e-9)
        return {
            "model_version": version,
            "model_lane": lane,
            "results": results,
            "total_latency_ms": float(total_ms),
            "throughput_per_sec": float(throughput),
        }

    def register_candidate(
        self,
        version: str,
        model_name: str,
        architecture: str,
        onnx_path: Path,
        test_metrics: dict[str, Any],
        benchmark: dict[str, Any],
        onnx_info: dict[str, Any],
        fairness_gate_passed: bool,
        set_as_challenger: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            resolved_path = Path(onnx_path).resolve()
            sess = create_onnx_session(resolved_path)

            entry = {
                "model_version": version,
                "model_key": architecture,
                "model_name": model_name,
                "architecture": architecture,
                "role": "challenger" if set_as_challenger else "candidate",
                "onnx_path": str(resolved_path),
                "approve_threshold": float(test_metrics["approve_threshold"]),
                "reject_threshold": float(test_metrics["reject_threshold"]),
                "test_metrics": test_metrics,
                "benchmark": benchmark,
                "onnx": onnx_info,
                "fairness_gate_passed": bool(fairness_gate_passed),
                "registered_at": _utc_now_iso(),
            }

            if set_as_challenger:
                prev_ch = self._registry.get("challenger_version", "")
                if prev_ch and prev_ch in self._registry["models"] and prev_ch != self._registry["champion_version"]:
                    old_arch = self._registry["models"][prev_ch]["architecture"]
                    self._registry["models"][prev_ch]["role"] = (
                        "baseline" if old_arch == "logistic_regression" else "archived"
                    )
                self._registry["challenger_version"] = version

            self._registry["models"][version] = entry
            self._sessions[version] = sess
            self._registry["updated_at"] = _utc_now_iso()
            _atomic_write_json(self.registry_path, self._registry)
            return json.loads(json.dumps(entry))

    def promote_model(
        self,
        target_version: str,
        requested_by: str,
        fairness_gate_passed: bool,
        force_override: bool = False,
        override_reason: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if target_version not in self._registry["models"]:
                raise KeyError(f"Versi model target tidak ditemukan: {target_version}")

            prev_champion = self._registry["champion_version"]
            if target_version == prev_champion:
                return {
                    "promoted": True,
                    "previous_champion": prev_champion,
                    "new_champion": target_version,
                    "fairness_gate_passed": fairness_gate_passed,
                    "message": f"Model {target_version} sudah aktif sebagai Champion.",
                }

            if not fairness_gate_passed and not force_override:
                return {
                    "promoted": False,
                    "previous_champion": prev_champion,
                    "new_champion": prev_champion,
                    "fairness_gate_passed": False,
                    "message": (
                        f"Promosi {target_version} diblokir otomatis oleh Fairness Gate. "
                        "Perbaiki disparitas subkelompok atau ajukan override resmi dengan alasan audit."
                    ),
                }

            if not fairness_gate_passed and force_override and not override_reason.strip():
                raise ValueError("Alasan override wajib diisi saat mempromosikan model yang tidak lulus Fairness Gate.")

            # Ensure session is ready before swapping active pointer
            self.get_onnx_session(target_version)

            if prev_champion in self._registry["models"]:
                self._registry["models"][prev_champion]["role"] = "challenger"
                self._registry["challenger_version"] = prev_champion

            self._registry["models"][target_version]["role"] = "champion"
            self._registry["models"][target_version]["fairness_gate_passed"] = bool(fairness_gate_passed)
            self._registry["previous_champion"] = prev_champion
            self._registry["champion_version"] = target_version
            self._registry["updated_at"] = _utc_now_iso()
            self._registry.setdefault("history", []).append(
                {
                    "action": "PROMOTE",
                    "from_version": prev_champion,
                    "to_version": target_version,
                    "requested_by": requested_by or "system",
                    "fairness_gate_passed": bool(fairness_gate_passed),
                    "force_override": bool(force_override),
                    "reason": override_reason or "Promosi model lulus Fairness Gate",
                    "timestamp": _utc_now_iso(),
                }
            )
            _atomic_write_json(self.registry_path, self._registry)

            msg = f"Model {target_version} berhasil dipromosikan menggantikan {prev_champion}."
            if not fairness_gate_passed and force_override:
                msg = (
                    f"Model {target_version} dipromosikan dengan override audit "
                    f"oleh {requested_by or 'admin'}. Alasan: {override_reason}."
                )
            return {
                "promoted": True,
                "previous_champion": prev_champion,
                "new_champion": target_version,
                "fairness_gate_passed": bool(fairness_gate_passed),
                "message": msg,
            }

    def rollback_model(
        self,
        target_version: str = "",
        requested_by: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            prev_champion = self._registry["champion_version"]
            resolved_target = target_version.strip() or self._registry.get("previous_champion", "")
            if not resolved_target:
                raise ValueError("Tidak ada versi champion sebelumnya yang tersedia untuk rollback.")
            if resolved_target not in self._registry["models"]:
                raise KeyError(f"Versi target rollback tidak ditemukan: {resolved_target}")

            self.get_onnx_session(resolved_target)

            if prev_champion in self._registry["models"] and prev_champion != resolved_target:
                self._registry["models"][prev_champion]["role"] = "challenger"
                self._registry["challenger_version"] = prev_champion

            self._registry["models"][resolved_target]["role"] = "champion"
            self._registry["previous_champion"] = prev_champion
            self._registry["champion_version"] = resolved_target
            self._registry["updated_at"] = _utc_now_iso()
            self._registry.setdefault("history", []).append(
                {
                    "action": "ROLLBACK",
                    "from_version": prev_champion,
                    "to_version": resolved_target,
                    "requested_by": requested_by or "system",
                    "reason": reason or "Pemulihan cepat ke versi stabil sebelumnya",
                    "timestamp": _utc_now_iso(),
                }
            )
            _atomic_write_json(self.registry_path, self._registry)

            return {
                "rolled_back": True,
                "previous_champion": prev_champion,
                "active_champion": resolved_target,
                "message": f"Rollback berhasil: trafik Champion dikembalikan dari {prev_champion} ke {resolved_target}.",
            }
