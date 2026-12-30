"""gRPC CreditRiskService implementation backed by ONNX Runtime, SHAP, Fairness, and Drift."""

from __future__ import annotations

import logging
import os
import signal
import sys
import uuid
from concurrent import futures
from pathlib import Path
from typing import Any

import grpc

from crystal_ml.explainability.shap_explainer import CreditRiskExplainer
from crystal_ml.fairness.audit import FairnessAuditor
from crystal_ml.grpc_gen import credit_risk_pb2 as pb
from crystal_ml.grpc_gen import credit_risk_pb2_grpc as pb_grpc
from crystal_ml.monitoring.drift import DriftMonitor
from crystal_ml.monitoring.retrainer import AsyncRetrainer
from crystal_ml.serving.model_manager import ModelManager, proto_features_to_dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("crystal_ml.grpc_server")

RISK_TIER_MAP = {
    "APPROVE": pb.APPROVE,
    "MANUAL_REVIEW": pb.MANUAL_REVIEW,
    "REJECT": pb.REJECT,
}

DIRECTION_MAP = {
    "INCREASE_RISK": pb.INCREASE_RISK,
    "DECREASE_RISK": pb.DECREASE_RISK,
}

DRIFT_STATUS_MAP = {
    "NORMAL": pb.NORMAL,
    "WARNING": pb.WARNING,
    "CRITICAL": pb.CRITICAL,
}

RETRAIN_STATE_MAP = {
    "QUEUED": pb.QUEUED,
    "RUNNING": pb.RUNNING,
    "COMPLETED": pb.COMPLETED,
    "FAILED": pb.FAILED,
}


def _to_eval_metrics_proto(m: dict[str, Any] | None) -> pb.EvaluationMetrics:
    if not m:
        return pb.EvaluationMetrics()
    cm = m.get("confusion_matrix", {})
    return pb.EvaluationMetrics(
        recall=float(m.get("recall", 0.0)),
        precision=float(m.get("precision", 0.0)),
        f1=float(m.get("f1", 0.0)),
        roc_auc=float(m.get("roc_auc", 0.0)),
        pr_auc=float(m.get("pr_auc", 0.0)),
        accuracy=float(m.get("accuracy", 0.0)),
        confusion_matrix=pb.ConfusionMatrix(
            tn=int(cm.get("tn", 0)),
            fp=int(cm.get("fp", 0)),
            fn=int(cm.get("fn", 0)),
            tp=int(cm.get("tp", 0)),
        ),
        approve_threshold=float(m.get("approve_threshold", 0.0)),
        reject_threshold=float(m.get("reject_threshold", 0.0)),
    )


def _to_benchmark_proto(b: dict[str, Any] | None) -> pb.ModelBenchmark:
    if not b:
        return pb.ModelBenchmark()
    return pb.ModelBenchmark(
        native_p50_ms=float(b.get("native_p50_ms", 0.0)),
        native_p95_ms=float(b.get("native_p95_ms", 0.0)),
        native_p99_ms=float(b.get("native_p99_ms", 0.0)),
        onnx_p50_ms=float(b.get("onnx_p50_ms", 0.0)),
        onnx_p95_ms=float(b.get("onnx_p95_ms", 0.0)),
        onnx_p99_ms=float(b.get("onnx_p99_ms", 0.0)),
        native_batch500_ms=float(b.get("native_batch500_ms", 0.0)),
        onnx_batch500_ms=float(b.get("onnx_batch500_ms", 0.0)),
        onnx_throughput_per_sec=float(b.get("onnx_throughput_per_sec", 0.0)),
        onnx_max_abs_diff=float(b.get("onnx_max_abs_diff", 0.0)),
    )


class CreditRiskServicer(pb_grpc.CreditRiskServiceServicer):
    """Implements all 10 RPCs defined in proto/credit_risk.proto."""

    def __init__(
        self,
        model_manager: ModelManager,
        explainer: CreditRiskExplainer,
        fairness_auditor: FairnessAuditor,
        drift_monitor: DriftMonitor,
        retrainer: AsyncRetrainer,
    ) -> None:
        self.model_manager = model_manager
        self.explainer = explainer
        self.fairness_auditor = fairness_auditor
        self.drift_monitor = drift_monitor
        self.retrainer = retrainer

    def Health(self, request: pb.HealthRequest, context: grpc.ServicerContext) -> pb.HealthResponse:
        info = self.model_manager.get_health_info()
        return pb.HealthResponse(
            status=info["status"],
            champion_version=info["champion_version"],
            challenger_version=info["challenger_version"],
            loaded_models=info["loaded_models"],
            uptime_started_at=info["uptime_started_at"],
        )

    def Score(self, request: pb.ScoreRequest, context: grpc.ServicerContext) -> pb.ScoreResponse:
        if not request.HasField("features"):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Field features wajib diisi.")
        req_id = request.request_id or f"req-{uuid.uuid4().hex[:10]}"
        feat_dict = proto_features_to_dict(request.features)
        try:
            scored = self.model_manager.score_single(feat_dict, model_lane=request.model_lane or "champion")
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, f"Gagal menjalankan inferensi: {exc}")

        contributions_proto: list[pb.FeatureContribution] = []
        if request.include_explanation:
            exps = self.explainer.explain_single(
                model_version=scored["model_version"],
                architecture=scored["architecture"],
                features_dict=feat_dict,
                X_f32=scored["features_matrix"],
                top_k=5,
            )
            contributions_proto = [
                pb.FeatureContribution(
                    feature_name=e["feature_name"],
                    label_id=e["label_id"],
                    impact_value=e["impact_value"],
                    direction=DIRECTION_MAP.get(e["direction"], pb.CONTRIBUTION_DIRECTION_UNSPECIFIED),
                    explanation_id=e["explanation_id"],
                )
                for e in exps
            ]

        return pb.ScoreResponse(
            request_id=req_id,
            model_version=scored["model_version"],
            model_lane=scored["model_lane"],
            default_probability=scored["default_probability"],
            risk_tier=RISK_TIER_MAP.get(scored["risk_tier"], pb.RISK_TIER_UNSPECIFIED),
            inference_latency_ms=scored["inference_latency_ms"],
            explanations=contributions_proto,
            approve_threshold=scored["approve_threshold"],
            reject_threshold=scored["reject_threshold"],
        )

    def BatchScore(self, request: pb.BatchScoreRequest, context: grpc.ServicerContext) -> pb.BatchScoreResponse:
        if not request.items:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Daftar items BatchScore tidak boleh kosong.")
        batch_id = request.batch_id or f"batch-{uuid.uuid4().hex[:10]}"
        features_list = [proto_features_to_dict(item.features) for item in request.items]
        try:
            batch_out = self.model_manager.score_batch(
                features_list, model_lane=request.model_lane or "champion"
            )
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, f"Gagal menjalankan BatchScore: {exc}")

        results_proto = [
            pb.ScoreResponse(
                request_id=request.items[idx].request_id or f"{batch_id}-{idx}",
                model_version=res["model_version"],
                model_lane=res["model_lane"],
                default_probability=res["default_probability"],
                risk_tier=RISK_TIER_MAP.get(res["risk_tier"], pb.RISK_TIER_UNSPECIFIED),
                inference_latency_ms=res["inference_latency_ms"],
                approve_threshold=res["approve_threshold"],
                reject_threshold=res["reject_threshold"],
            )
            for idx, res in enumerate(batch_out["results"])
        ]

        return pb.BatchScoreResponse(
            batch_id=batch_id,
            model_version=batch_out["model_version"],
            model_lane=batch_out["model_lane"],
            results=results_proto,
            total_latency_ms=batch_out["total_latency_ms"],
            throughput_per_sec=batch_out["throughput_per_sec"],
        )

    def GetModelCard(self, request: pb.ModelCardRequest, context: grpc.ServicerContext) -> pb.ModelCardResponse:
        summary = self.model_manager.evaluation_summary
        registry = self.model_manager.get_registry_snapshot()
        target_ver = request.model_version.strip() or registry["champion_version"]
        if target_ver not in registry["models"]:
            context.abort(grpc.StatusCode.NOT_FOUND, f"Versi model tidak ditemukan: {target_ver}")

        active_entry = registry["models"][target_ver]
        all_models_proto = [
            pb.ModelSummary(
                model_version=entry["model_version"],
                model_name=entry["model_name"],
                architecture=entry["architecture"],
                role=entry["role"],
                test_metrics=_to_eval_metrics_proto(entry.get("test_metrics")),
                benchmark=_to_benchmark_proto(entry.get("benchmark")),
            )
            for entry in registry["models"].values()
        ]

        ds = summary["dataset"]
        return pb.ModelCardResponse(
            model_version=active_entry["model_version"],
            model_name=active_entry["model_name"],
            dataset_name=ds["name"],
            total_rows=int(ds["total_rows"]),
            train_rows=int(ds["train_rows"]),
            val_rows=int(ds["val_rows"]),
            test_rows=int(ds["test_rows"]),
            positive_rate=float(ds["positive_rate"]),
            intended_use_id=(
                "Digunakan sebagai pendukung keputusan awal penilaian risiko gagal bayar kartu kredit "
                "dengan tiga zona risiko (APPROVE, MANUAL_REVIEW, REJECT). Keputusan penolakan wajib "
                "disertai alasan utama dan jalur peninjauan manusia."
            ),
            limitations_id=[
                "Data pelatihan berasal dari dataset historis UCI Taiwan (2005), sehingga perlu penyesuaian "
                "ulang dan kalibrasi sebelum diterapkan pada portofolio nasabah Indonesia.",
                "Status gagal bayar memiliki jeda pelabelan (delayed labels), sehingga pemantauan awal "
                "mengandalkan PSI fitur dan skor prediksi.",
                "Model tidak dirancang untuk menggantikan keputusan akhir analis kredit pada kasus "
                "keberatan atau nilai pinjaman besar.",
            ],
            ethical_considerations_id=[
                "Kolom PII mentah (nama, NIK, nomor rekening) dilarang masuk ke layanan ML maupun log audit.",
                "Atribut sensitif (SEX, EDUCATION, MARRIAGE, AGE) diaudit berkala menggunakan Equal Opportunity "
                "dan korelasi variabel proksi.",
                "Promosi model kandidat baru diblokir otomatis oleh Fairness Gate bila terjadi penurunan "
                "recall subkelompok melewati batas toleransi 0,05.",
            ],
            test_metrics=_to_eval_metrics_proto(active_entry.get("test_metrics")),
            benchmark=_to_benchmark_proto(active_entry.get("benchmark")),
            all_models=all_models_proto,
            generated_at=summary["generated_at"],
        )

    def GetFairnessAudit(
        self,
        request: pb.FairnessAuditRequest,
        context: grpc.ServicerContext,
    ) -> pb.FairnessAuditResponse:
        try:
            rep = self.fairness_auditor.evaluate_fairness(
                model_version=request.model_version.strip() or None,
                compare_with_version=request.compare_with_version.strip() or None,
                persist=False,
            )
        except KeyError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, f"Gagal menjalankan audit fairness: {exc}")

        groups_proto = [
            pb.GroupFairnessMetric(
                attribute=g["attribute"],
                group_label=g["group_label"],
                sample_count=int(g["sample_count"]),
                positive_label_rate=float(g["positive_label_rate"]),
                selection_rate=float(g["selection_rate"]),
                true_positive_rate=float(g["true_positive_rate"]),
                false_positive_rate=float(g["false_positive_rate"]),
                equal_opportunity_gap=float(g["equal_opportunity_gap"]),
                meets_threshold=bool(g["meets_threshold"]),
            )
            for g in rep["group_metrics"]
        ]
        proxies_proto = [
            pb.ProxyCorrelation(
                sensitive_attribute=p["sensitive_attribute"],
                feature_name=p["feature_name"],
                feature_label_id=p["feature_label_id"],
                correlation=float(p["correlation"]),
                risk_level=p["risk_level"],
            )
            for p in rep["proxy_correlations"]
        ]
        return pb.FairnessAuditResponse(
            model_version=rep["model_version"],
            overall_recall=float(rep["overall_recall"]),
            max_equal_opportunity_gap=float(rep["max_equal_opportunity_gap"]),
            max_subgroup_recall_drop=float(rep["max_subgroup_recall_drop"]),
            fairness_gate_passed=bool(rep["fairness_gate_passed"]),
            gate_reason_id=rep["gate_reason_id"],
            group_metrics=groups_proto,
            proxy_correlations=proxies_proto,
            evaluated_at=rep["evaluated_at"],
        )

    def AnalyzeDrift(self, request: pb.DriftRequest, context: grpc.ServicerContext) -> pb.DriftResponse:
        custom_samples = [proto_features_to_dict(s) for s in request.samples] if request.samples else None
        try:
            rep = self.drift_monitor.analyze_drift(
                scenario=request.scenario or "normal",
                custom_samples=custom_samples,
                delayed_label_default_rate=float(request.delayed_label_default_rate),
            )
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, f"Gagal menganalisis drift: {exc}")

        drifts_proto = [
            pb.FeatureDrift(
                feature_name=d["feature_name"],
                label_id=d["label_id"],
                psi=float(d["psi"]),
                baseline_mean=float(d["baseline_mean"]),
                current_mean=float(d["current_mean"]),
                status=DRIFT_STATUS_MAP.get(d["status"], pb.DRIFT_STATUS_UNSPECIFIED),
            )
            for d in rep["feature_drifts"]
        ]
        return pb.DriftResponse(
            snapshot_id=rep["snapshot_id"],
            scenario=rep["scenario"],
            model_version=rep["model_version"],
            overall_psi=float(rep["overall_psi"]),
            score_drift_psi=float(rep["score_drift_psi"]),
            status=DRIFT_STATUS_MAP.get(rep["status"], pb.DRIFT_STATUS_UNSPECIFIED),
            diagnosis_id=rep["diagnosis_id"],
            recommended_action_id=rep["recommended_action_id"],
            retrain_recommended=bool(rep["retrain_recommended"]),
            sample_count=int(rep["sample_count"]),
            feature_drifts=drifts_proto,
            evaluated_at=rep["evaluated_at"],
        )

    def TriggerRetrain(self, request: pb.RetrainRequest, context: grpc.ServicerContext) -> pb.RetrainResponse:
        try:
            res = self.retrainer.trigger_retrain(
                triggered_by=request.triggered_by,
                reason=request.reason,
                scenario=request.scenario,
                architecture=request.architecture or "lightgbm",
            )
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

        return pb.RetrainResponse(
            job_id=res["job_id"],
            state=RETRAIN_STATE_MAP.get(res["state"], pb.RETRAIN_STATE_UNSPECIFIED),
            message=res["message"],
        )

    def GetRetrainStatus(
        self,
        request: pb.RetrainStatusRequest,
        context: grpc.ServicerContext,
    ) -> pb.RetrainStatusResponse:
        try:
            st = self.retrainer.get_status(request.job_id)
        except KeyError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))

        return pb.RetrainStatusResponse(
            job_id=st["job_id"],
            state=RETRAIN_STATE_MAP.get(st["state"], pb.RETRAIN_STATE_UNSPECIFIED),
            progress_percent=int(st["progress_percent"]),
            stage_message=st["stage_message"],
            candidate_version=st["candidate_version"],
            candidate_metrics=_to_eval_metrics_proto(st["candidate_metrics"]),
            champion_metrics=_to_eval_metrics_proto(st["champion_metrics"]),
            fairness_gate_passed=bool(st["fairness_gate_passed"]),
            error_message=st["error_message"],
            updated_at=st["updated_at"],
        )

    def PromoteModel(self, request: pb.PromoteRequest, context: grpc.ServicerContext) -> pb.PromoteResponse:
        target = request.target_version.strip()
        if not target:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "target_version wajib diisi.")

        champ = self.model_manager.get_health_info()["champion_version"]
        try:
            audit_rep = self.fairness_auditor.evaluate_fairness(
                model_version=target,
                compare_with_version=champ,
                persist=False,
            )
            res = self.model_manager.promote_model(
                target_version=target,
                requested_by=request.requested_by,
                fairness_gate_passed=bool(audit_rep["fairness_gate_passed"]),
                force_override=bool(request.force_override),
                override_reason=request.override_reason,
            )
        except KeyError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except ValueError as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))

        return pb.PromoteResponse(
            promoted=bool(res["promoted"]),
            previous_champion=res["previous_champion"],
            new_champion=res["new_champion"],
            fairness_gate_passed=bool(res["fairness_gate_passed"]),
            message=res["message"],
        )

    def RollbackModel(self, request: pb.RollbackRequest, context: grpc.ServicerContext) -> pb.RollbackResponse:
        try:
            res = self.model_manager.rollback_model(
                target_version=request.target_version,
                requested_by=request.requested_by,
                reason=request.reason,
            )
        except KeyError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        except ValueError as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))

        return pb.RollbackResponse(
            rolled_back=bool(res["rolled_back"]),
            previous_champion=res["previous_champion"],
            active_champion=res["active_champion"],
            message=res["message"],
        )


def create_grpc_server(
    bind_address: str = "[::]:50051",
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    processed_dir: Path | None = None,
    fast_retrain: bool = False,
) -> tuple[grpc.Server, int, CreditRiskServicer]:
    mm_kwargs: dict[str, Any] = {}
    if models_dir is not None:
        mm_kwargs["models_dir"] = models_dir
    if reports_dir is not None:
        mm_kwargs["reports_dir"] = reports_dir
    if processed_dir is not None:
        mm_kwargs["processed_dir"] = processed_dir

    model_manager = ModelManager(**mm_kwargs)
    explainer = CreditRiskExplainer(model_manager)
    fairness_auditor = FairnessAuditor(model_manager)
    drift_monitor = DriftMonitor(model_manager)
    retrainer = AsyncRetrainer(model_manager, fairness_auditor, default_fast_mode=fast_retrain)

    servicer = CreditRiskServicer(
        model_manager=model_manager,
        explainer=explainer,
        fairness_auditor=fairness_auditor,
        drift_monitor=drift_monitor,
        retrainer=retrainer,
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    pb_grpc.add_CreditRiskServiceServicer_to_server(servicer, server)
    bound_port = server.add_insecure_port(bind_address)
    return server, bound_port, servicer


def serve() -> None:
    port = os.getenv("GRPC_PORT", "50051")
    bind_addr = f"[::]:{port}"
    server, bound_port, servicer = create_grpc_server(bind_address=bind_addr)
    server.start()
    logger.info("CRYSTAL.AI gRPC server listening on port %d", bound_port)

    def _handle_stop(signum: int, _frame: Any) -> None:
        logger.info("Menerima sinyal %d, menghentikan server gRPC secara graceful...", signum)
        servicer.retrainer.shutdown()
        server.stop(grace=5)
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
