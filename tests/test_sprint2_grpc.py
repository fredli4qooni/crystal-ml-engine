"""Sprint 2 end-to-end integration tests for all 10 CreditRiskService gRPC RPCs."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Iterator

import grpc
import pytest

from crystal_ml.data.dataset import DEFAULT_PROCESSED_DIR, load_splits
from crystal_ml.grpc_gen import credit_risk_pb2 as pb
from crystal_ml.grpc_gen import credit_risk_pb2_grpc as pb_grpc
from crystal_ml.pipeline.train import DEFAULT_MODELS_DIR, DEFAULT_REPORTS_DIR
from crystal_ml.server.grpc_server import create_grpc_server


def _sample_proto_features(row: dict) -> pb.CreditFeatures:
    return pb.CreditFeatures(
        limit_bal=float(row["LIMIT_BAL"]),
        sex=int(row["SEX"]),
        education=int(row["EDUCATION"]),
        marriage=int(row["MARRIAGE"]),
        age=int(row["AGE"]),
        pay_0=int(row["PAY_0"]),
        pay_2=int(row["PAY_2"]),
        pay_3=int(row["PAY_3"]),
        pay_4=int(row["PAY_4"]),
        pay_5=int(row["PAY_5"]),
        pay_6=int(row["PAY_6"]),
        bill_amt1=float(row["BILL_AMT1"]),
        bill_amt2=float(row["BILL_AMT2"]),
        bill_amt3=float(row["BILL_AMT3"]),
        bill_amt4=float(row["BILL_AMT4"]),
        bill_amt5=float(row["BILL_AMT5"]),
        bill_amt6=float(row["BILL_AMT6"]),
        pay_amt1=float(row["PAY_AMT1"]),
        pay_amt2=float(row["PAY_AMT2"]),
        pay_amt3=float(row["PAY_AMT3"]),
        pay_amt4=float(row["PAY_AMT4"]),
        pay_amt5=float(row["PAY_AMT5"]),
        pay_amt6=float(row["PAY_AMT6"]),
    )


@pytest.fixture(scope="module")
def grpc_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[pb_grpc.CreditRiskServiceStub, Path, Path]]:
    tmp_root = tmp_path_factory.mktemp("crystal_grpc_test")
    models_tmp = tmp_root / "models"
    reports_tmp = tmp_root / "reports"
    models_tmp.mkdir()
    reports_tmp.mkdir()

    # Copy trained models & reports into isolated tmp directory so mutating RPCs never pollute artifacts
    for p in DEFAULT_MODELS_DIR.iterdir():
        if p.is_file():
            shutil.copy2(p, models_tmp / p.name)
    for name in ("evaluation_summary.json", "baseline_stats.json"):
        shutil.copy2(DEFAULT_REPORTS_DIR / name, reports_tmp / name)

    server, port, servicer = create_grpc_server(
        bind_address="127.0.0.1:0",
        models_dir=models_tmp,
        reports_dir=reports_tmp,
        processed_dir=DEFAULT_PROCESSED_DIR,
        fast_retrain=True,
    )
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = pb_grpc.CreditRiskServiceStub(channel)

    try:
        yield stub, models_tmp, reports_tmp
    finally:
        servicer.retrainer.shutdown()
        channel.close()
        server.stop(grace=1)


def test_health_rpc(grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path]) -> None:
    stub, _, _ = grpc_env
    resp = stub.Health(pb.HealthRequest())
    assert resp.status == "SERVING"
    assert resp.champion_version == "mlp-v1.0.0"
    assert resp.challenger_version == "lgbm-v1.0.0"
    assert "mlp-v1.0.0" in resp.loaded_models
    assert "lgbm-v1.0.0" in resp.loaded_models
    assert "lr-v1.0.0" in resp.loaded_models


def test_score_single_with_explanation_all_lanes(
    grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path],
) -> None:
    stub, _, _ = grpc_env
    _, _, test_df = load_splits()
    feats = _sample_proto_features(test_df.iloc[0].to_dict())

    for lane, expected_ver in (("champion", "mlp-v1.0.0"), ("challenger", "lgbm-v1.0.0"), ("baseline", "lr-v1.0.0")):
        resp = stub.Score(
            pb.ScoreRequest(
                request_id=f"test-{lane}",
                model_lane=lane,
                features=feats,
                include_explanation=True,
            )
        )
        assert resp.model_version == expected_ver
        assert 0.0 <= resp.default_probability <= 1.0
        assert resp.risk_tier in (pb.APPROVE, pb.MANUAL_REVIEW, pb.REJECT)
        assert resp.inference_latency_ms >= 0.0
        assert len(resp.explanations) == 5
        for exp in resp.explanations:
            assert exp.label_id != ""
            assert exp.explanation_id != ""
            assert "\u2014" not in exp.explanation_id
            assert exp.direction in (pb.INCREASE_RISK, pb.DECREASE_RISK)


def test_batch_score_vectorized(grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path]) -> None:
    stub, _, _ = grpc_env
    _, _, test_df = load_splits()
    items = [
        pb.ScoreRequest(
            request_id=f"b-{i}",
            model_lane="champion",
            features=_sample_proto_features(test_df.iloc[i].to_dict()),
        )
        for i in range(100)
    ]
    resp = stub.BatchScore(pb.BatchScoreRequest(batch_id="batch-test", model_lane="champion", items=items))
    assert len(resp.results) == 100
    assert resp.total_latency_ms > 0.0
    assert resp.throughput_per_sec > 0.0
    assert all(0.0 <= r.default_probability <= 1.0 for r in resp.results)


def test_get_model_card_single_source_of_truth(
    grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path],
) -> None:
    stub, _, reports_dir = grpc_env
    eval_summary = json.loads((reports_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    champ_metrics = eval_summary["models"]["mlp_deep_learning"]["test_metrics"]

    resp = stub.GetModelCard(pb.ModelCardRequest())
    assert resp.model_version == "mlp-v1.0.0"
    assert resp.total_rows == 30_000
    assert abs(resp.test_metrics.recall - champ_metrics["recall"]) < 1e-6
    assert abs(resp.test_metrics.pr_auc - champ_metrics["pr_auc"]) < 1e-6
    assert len(resp.all_models) >= 3
    assert "\u2014" not in resp.intended_use_id


def test_get_fairness_audit(grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path]) -> None:
    stub, _, _ = grpc_env
    resp = stub.GetFairnessAudit(pb.FairnessAuditRequest())
    assert resp.model_version == "mlp-v1.0.0"
    attrs = {g.attribute for g in resp.group_metrics}
    assert {"SEX", "EDUCATION", "MARRIAGE", "AGE_GROUP"}.issubset(attrs)
    assert len(resp.proxy_correlations) > 0
    assert "\u2014" not in resp.gate_reason_id


def test_analyze_drift_three_scenarios(grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path]) -> None:
    stub, _, _ = grpc_env

    normal = stub.AnalyzeDrift(pb.DriftRequest(scenario="normal"))
    assert normal.status == pb.NORMAL
    assert normal.overall_psi < 0.10
    assert normal.retrain_recommended is False

    data_drift = stub.AnalyzeDrift(pb.DriftRequest(scenario="data_drift"))
    assert data_drift.status in (pb.WARNING, pb.CRITICAL)
    assert data_drift.overall_psi >= 0.10
    assert data_drift.retrain_recommended is True
    assert "\u2014" not in data_drift.diagnosis_id

    concept_drift = stub.AnalyzeDrift(pb.DriftRequest(scenario="concept_drift"))
    assert concept_drift.status == pb.CRITICAL
    assert concept_drift.retrain_recommended is True
    assert "concept drift" in concept_drift.diagnosis_id.lower()


def test_trigger_retrain_and_poll_status(grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path]) -> None:
    stub, models_tmp, _ = grpc_env
    trig = stub.TriggerRetrain(
        pb.RetrainRequest(
            triggered_by="pytest-admin",
            reason="Uji pelatihan ulang otomatis",
            scenario="data_drift",
            architecture="lightgbm",
        )
    )
    assert trig.job_id != ""
    assert trig.state in (pb.QUEUED, pb.RUNNING)

    final = None
    deadline = time.time() + 45.0
    while time.time() < deadline:
        st = stub.GetRetrainStatus(pb.RetrainStatusRequest(job_id=trig.job_id))
        if st.state in (pb.COMPLETED, pb.FAILED):
            final = st
            break
        time.sleep(0.3)

    assert final is not None, "Job retraining tidak selesai sebelum batas waktu."
    assert final.state == pb.COMPLETED, f"Job retraining gagal: {final.error_message}"
    assert final.candidate_version.startswith("lgbm-v1.")
    assert (models_tmp / "candidates" / f"{final.candidate_version}.onnx").exists()
    assert final.candidate_metrics.pr_auc > 0.0


def test_promote_and_rollback_lifecycle(grpc_env: tuple[pb_grpc.CreditRiskServiceStub, Path, Path]) -> None:
    stub, _, _ = grpc_env
    health_before = stub.Health(pb.HealthRequest())
    original_champ = health_before.champion_version
    candidate = health_before.challenger_version

    audit = stub.GetFairnessAudit(
        pb.FairnessAuditRequest(model_version=candidate, compare_with_version=original_champ)
    )
    if not audit.fairness_gate_passed:
        # Must block promotion when Fairness Gate fails and force_override is False
        blocked = stub.PromoteModel(
            pb.PromoteRequest(target_version=candidate, requested_by="pytest-admin", force_override=False)
        )
        assert blocked.promoted is False
        assert blocked.new_champion == original_champ
        promoted = stub.PromoteModel(
            pb.PromoteRequest(
                target_version=candidate,
                requested_by="pytest-admin",
                force_override=True,
                override_reason="Uji integrasi lifecycle override",
            )
        )
        assert promoted.promoted is True
    else:
        promoted = stub.PromoteModel(
            pb.PromoteRequest(target_version=candidate, requested_by="pytest-admin", force_override=False)
        )
        assert promoted.promoted is True

    assert promoted.new_champion == candidate
    assert stub.Health(pb.HealthRequest()).champion_version == candidate

    rolled = stub.RollbackModel(
        pb.RollbackRequest(requested_by="pytest-admin", reason="Uji rollback ke versi awal")
    )
    assert rolled.rolled_back is True
    assert rolled.active_champion == original_champ
    assert stub.Health(pb.HealthRequest()).champion_version == original_champ
