from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class RiskTier(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RISK_TIER_UNSPECIFIED: _ClassVar[RiskTier]
    APPROVE: _ClassVar[RiskTier]
    MANUAL_REVIEW: _ClassVar[RiskTier]
    REJECT: _ClassVar[RiskTier]

class ContributionDirection(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CONTRIBUTION_DIRECTION_UNSPECIFIED: _ClassVar[ContributionDirection]
    INCREASE_RISK: _ClassVar[ContributionDirection]
    DECREASE_RISK: _ClassVar[ContributionDirection]

class DriftStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    DRIFT_STATUS_UNSPECIFIED: _ClassVar[DriftStatus]
    NORMAL: _ClassVar[DriftStatus]
    WARNING: _ClassVar[DriftStatus]
    CRITICAL: _ClassVar[DriftStatus]

class RetrainState(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    RETRAIN_STATE_UNSPECIFIED: _ClassVar[RetrainState]
    QUEUED: _ClassVar[RetrainState]
    RUNNING: _ClassVar[RetrainState]
    COMPLETED: _ClassVar[RetrainState]
    FAILED: _ClassVar[RetrainState]
RISK_TIER_UNSPECIFIED: RiskTier
APPROVE: RiskTier
MANUAL_REVIEW: RiskTier
REJECT: RiskTier
CONTRIBUTION_DIRECTION_UNSPECIFIED: ContributionDirection
INCREASE_RISK: ContributionDirection
DECREASE_RISK: ContributionDirection
DRIFT_STATUS_UNSPECIFIED: DriftStatus
NORMAL: DriftStatus
WARNING: DriftStatus
CRITICAL: DriftStatus
RETRAIN_STATE_UNSPECIFIED: RetrainState
QUEUED: RetrainState
RUNNING: RetrainState
COMPLETED: RetrainState
FAILED: RetrainState

class CreditFeatures(_message.Message):
    __slots__ = ("limit_bal", "sex", "education", "marriage", "age", "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6", "bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6", "pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6")
    LIMIT_BAL_FIELD_NUMBER: _ClassVar[int]
    SEX_FIELD_NUMBER: _ClassVar[int]
    EDUCATION_FIELD_NUMBER: _ClassVar[int]
    MARRIAGE_FIELD_NUMBER: _ClassVar[int]
    AGE_FIELD_NUMBER: _ClassVar[int]
    PAY_0_FIELD_NUMBER: _ClassVar[int]
    PAY_2_FIELD_NUMBER: _ClassVar[int]
    PAY_3_FIELD_NUMBER: _ClassVar[int]
    PAY_4_FIELD_NUMBER: _ClassVar[int]
    PAY_5_FIELD_NUMBER: _ClassVar[int]
    PAY_6_FIELD_NUMBER: _ClassVar[int]
    BILL_AMT1_FIELD_NUMBER: _ClassVar[int]
    BILL_AMT2_FIELD_NUMBER: _ClassVar[int]
    BILL_AMT3_FIELD_NUMBER: _ClassVar[int]
    BILL_AMT4_FIELD_NUMBER: _ClassVar[int]
    BILL_AMT5_FIELD_NUMBER: _ClassVar[int]
    BILL_AMT6_FIELD_NUMBER: _ClassVar[int]
    PAY_AMT1_FIELD_NUMBER: _ClassVar[int]
    PAY_AMT2_FIELD_NUMBER: _ClassVar[int]
    PAY_AMT3_FIELD_NUMBER: _ClassVar[int]
    PAY_AMT4_FIELD_NUMBER: _ClassVar[int]
    PAY_AMT5_FIELD_NUMBER: _ClassVar[int]
    PAY_AMT6_FIELD_NUMBER: _ClassVar[int]
    limit_bal: float
    sex: int
    education: int
    marriage: int
    age: int
    pay_0: int
    pay_2: int
    pay_3: int
    pay_4: int
    pay_5: int
    pay_6: int
    bill_amt1: float
    bill_amt2: float
    bill_amt3: float
    bill_amt4: float
    bill_amt5: float
    bill_amt6: float
    pay_amt1: float
    pay_amt2: float
    pay_amt3: float
    pay_amt4: float
    pay_amt5: float
    pay_amt6: float
    def __init__(self, limit_bal: _Optional[float] = ..., sex: _Optional[int] = ..., education: _Optional[int] = ..., marriage: _Optional[int] = ..., age: _Optional[int] = ..., pay_0: _Optional[int] = ..., pay_2: _Optional[int] = ..., pay_3: _Optional[int] = ..., pay_4: _Optional[int] = ..., pay_5: _Optional[int] = ..., pay_6: _Optional[int] = ..., bill_amt1: _Optional[float] = ..., bill_amt2: _Optional[float] = ..., bill_amt3: _Optional[float] = ..., bill_amt4: _Optional[float] = ..., bill_amt5: _Optional[float] = ..., bill_amt6: _Optional[float] = ..., pay_amt1: _Optional[float] = ..., pay_amt2: _Optional[float] = ..., pay_amt3: _Optional[float] = ..., pay_amt4: _Optional[float] = ..., pay_amt5: _Optional[float] = ..., pay_amt6: _Optional[float] = ...) -> None: ...

class FeatureContribution(_message.Message):
    __slots__ = ("feature_name", "label_id", "impact_value", "direction", "explanation_id")
    FEATURE_NAME_FIELD_NUMBER: _ClassVar[int]
    LABEL_ID_FIELD_NUMBER: _ClassVar[int]
    IMPACT_VALUE_FIELD_NUMBER: _ClassVar[int]
    DIRECTION_FIELD_NUMBER: _ClassVar[int]
    EXPLANATION_ID_FIELD_NUMBER: _ClassVar[int]
    feature_name: str
    label_id: str
    impact_value: float
    direction: ContributionDirection
    explanation_id: str
    def __init__(self, feature_name: _Optional[str] = ..., label_id: _Optional[str] = ..., impact_value: _Optional[float] = ..., direction: _Optional[_Union[ContributionDirection, str]] = ..., explanation_id: _Optional[str] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthResponse(_message.Message):
    __slots__ = ("status", "champion_version", "challenger_version", "loaded_models", "uptime_started_at")
    STATUS_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_VERSION_FIELD_NUMBER: _ClassVar[int]
    CHALLENGER_VERSION_FIELD_NUMBER: _ClassVar[int]
    LOADED_MODELS_FIELD_NUMBER: _ClassVar[int]
    UPTIME_STARTED_AT_FIELD_NUMBER: _ClassVar[int]
    status: str
    champion_version: str
    challenger_version: str
    loaded_models: _containers.RepeatedScalarFieldContainer[str]
    uptime_started_at: str
    def __init__(self, status: _Optional[str] = ..., champion_version: _Optional[str] = ..., challenger_version: _Optional[str] = ..., loaded_models: _Optional[_Iterable[str]] = ..., uptime_started_at: _Optional[str] = ...) -> None: ...

class ScoreRequest(_message.Message):
    __slots__ = ("request_id", "model_lane", "features", "include_explanation")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_LANE_FIELD_NUMBER: _ClassVar[int]
    FEATURES_FIELD_NUMBER: _ClassVar[int]
    INCLUDE_EXPLANATION_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    model_lane: str
    features: CreditFeatures
    include_explanation: bool
    def __init__(self, request_id: _Optional[str] = ..., model_lane: _Optional[str] = ..., features: _Optional[_Union[CreditFeatures, _Mapping]] = ..., include_explanation: _Optional[bool] = ...) -> None: ...

class ScoreResponse(_message.Message):
    __slots__ = ("request_id", "model_version", "model_lane", "default_probability", "risk_tier", "inference_latency_ms", "explanations", "approve_threshold", "reject_threshold")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    MODEL_LANE_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_PROBABILITY_FIELD_NUMBER: _ClassVar[int]
    RISK_TIER_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    EXPLANATIONS_FIELD_NUMBER: _ClassVar[int]
    APPROVE_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    REJECT_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    model_version: str
    model_lane: str
    default_probability: float
    risk_tier: RiskTier
    inference_latency_ms: float
    explanations: _containers.RepeatedCompositeFieldContainer[FeatureContribution]
    approve_threshold: float
    reject_threshold: float
    def __init__(self, request_id: _Optional[str] = ..., model_version: _Optional[str] = ..., model_lane: _Optional[str] = ..., default_probability: _Optional[float] = ..., risk_tier: _Optional[_Union[RiskTier, str]] = ..., inference_latency_ms: _Optional[float] = ..., explanations: _Optional[_Iterable[_Union[FeatureContribution, _Mapping]]] = ..., approve_threshold: _Optional[float] = ..., reject_threshold: _Optional[float] = ...) -> None: ...

class BatchScoreRequest(_message.Message):
    __slots__ = ("batch_id", "model_lane", "items")
    BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_LANE_FIELD_NUMBER: _ClassVar[int]
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    batch_id: str
    model_lane: str
    items: _containers.RepeatedCompositeFieldContainer[ScoreRequest]
    def __init__(self, batch_id: _Optional[str] = ..., model_lane: _Optional[str] = ..., items: _Optional[_Iterable[_Union[ScoreRequest, _Mapping]]] = ...) -> None: ...

class BatchScoreResponse(_message.Message):
    __slots__ = ("batch_id", "model_version", "model_lane", "results", "total_latency_ms", "throughput_per_sec")
    BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    MODEL_LANE_FIELD_NUMBER: _ClassVar[int]
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    THROUGHPUT_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    batch_id: str
    model_version: str
    model_lane: str
    results: _containers.RepeatedCompositeFieldContainer[ScoreResponse]
    total_latency_ms: float
    throughput_per_sec: float
    def __init__(self, batch_id: _Optional[str] = ..., model_version: _Optional[str] = ..., model_lane: _Optional[str] = ..., results: _Optional[_Iterable[_Union[ScoreResponse, _Mapping]]] = ..., total_latency_ms: _Optional[float] = ..., throughput_per_sec: _Optional[float] = ...) -> None: ...

class ConfusionMatrix(_message.Message):
    __slots__ = ("tn", "fp", "fn", "tp")
    TN_FIELD_NUMBER: _ClassVar[int]
    FP_FIELD_NUMBER: _ClassVar[int]
    FN_FIELD_NUMBER: _ClassVar[int]
    TP_FIELD_NUMBER: _ClassVar[int]
    tn: int
    fp: int
    fn: int
    tp: int
    def __init__(self, tn: _Optional[int] = ..., fp: _Optional[int] = ..., fn: _Optional[int] = ..., tp: _Optional[int] = ...) -> None: ...

class EvaluationMetrics(_message.Message):
    __slots__ = ("recall", "precision", "f1", "roc_auc", "pr_auc", "accuracy", "confusion_matrix", "approve_threshold", "reject_threshold")
    RECALL_FIELD_NUMBER: _ClassVar[int]
    PRECISION_FIELD_NUMBER: _ClassVar[int]
    F1_FIELD_NUMBER: _ClassVar[int]
    ROC_AUC_FIELD_NUMBER: _ClassVar[int]
    PR_AUC_FIELD_NUMBER: _ClassVar[int]
    ACCURACY_FIELD_NUMBER: _ClassVar[int]
    CONFUSION_MATRIX_FIELD_NUMBER: _ClassVar[int]
    APPROVE_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    REJECT_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    recall: float
    precision: float
    f1: float
    roc_auc: float
    pr_auc: float
    accuracy: float
    confusion_matrix: ConfusionMatrix
    approve_threshold: float
    reject_threshold: float
    def __init__(self, recall: _Optional[float] = ..., precision: _Optional[float] = ..., f1: _Optional[float] = ..., roc_auc: _Optional[float] = ..., pr_auc: _Optional[float] = ..., accuracy: _Optional[float] = ..., confusion_matrix: _Optional[_Union[ConfusionMatrix, _Mapping]] = ..., approve_threshold: _Optional[float] = ..., reject_threshold: _Optional[float] = ...) -> None: ...

class ModelBenchmark(_message.Message):
    __slots__ = ("native_p50_ms", "native_p95_ms", "native_p99_ms", "onnx_p50_ms", "onnx_p95_ms", "onnx_p99_ms", "native_batch500_ms", "onnx_batch500_ms", "onnx_throughput_per_sec", "onnx_max_abs_diff")
    NATIVE_P50_MS_FIELD_NUMBER: _ClassVar[int]
    NATIVE_P95_MS_FIELD_NUMBER: _ClassVar[int]
    NATIVE_P99_MS_FIELD_NUMBER: _ClassVar[int]
    ONNX_P50_MS_FIELD_NUMBER: _ClassVar[int]
    ONNX_P95_MS_FIELD_NUMBER: _ClassVar[int]
    ONNX_P99_MS_FIELD_NUMBER: _ClassVar[int]
    NATIVE_BATCH500_MS_FIELD_NUMBER: _ClassVar[int]
    ONNX_BATCH500_MS_FIELD_NUMBER: _ClassVar[int]
    ONNX_THROUGHPUT_PER_SEC_FIELD_NUMBER: _ClassVar[int]
    ONNX_MAX_ABS_DIFF_FIELD_NUMBER: _ClassVar[int]
    native_p50_ms: float
    native_p95_ms: float
    native_p99_ms: float
    onnx_p50_ms: float
    onnx_p95_ms: float
    onnx_p99_ms: float
    native_batch500_ms: float
    onnx_batch500_ms: float
    onnx_throughput_per_sec: float
    onnx_max_abs_diff: float
    def __init__(self, native_p50_ms: _Optional[float] = ..., native_p95_ms: _Optional[float] = ..., native_p99_ms: _Optional[float] = ..., onnx_p50_ms: _Optional[float] = ..., onnx_p95_ms: _Optional[float] = ..., onnx_p99_ms: _Optional[float] = ..., native_batch500_ms: _Optional[float] = ..., onnx_batch500_ms: _Optional[float] = ..., onnx_throughput_per_sec: _Optional[float] = ..., onnx_max_abs_diff: _Optional[float] = ...) -> None: ...

class ModelSummary(_message.Message):
    __slots__ = ("model_version", "model_name", "architecture", "role", "test_metrics", "benchmark")
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    TEST_METRICS_FIELD_NUMBER: _ClassVar[int]
    BENCHMARK_FIELD_NUMBER: _ClassVar[int]
    model_version: str
    model_name: str
    architecture: str
    role: str
    test_metrics: EvaluationMetrics
    benchmark: ModelBenchmark
    def __init__(self, model_version: _Optional[str] = ..., model_name: _Optional[str] = ..., architecture: _Optional[str] = ..., role: _Optional[str] = ..., test_metrics: _Optional[_Union[EvaluationMetrics, _Mapping]] = ..., benchmark: _Optional[_Union[ModelBenchmark, _Mapping]] = ...) -> None: ...

class ModelCardRequest(_message.Message):
    __slots__ = ("model_version",)
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    model_version: str
    def __init__(self, model_version: _Optional[str] = ...) -> None: ...

class ModelCardResponse(_message.Message):
    __slots__ = ("model_version", "model_name", "dataset_name", "total_rows", "train_rows", "val_rows", "test_rows", "positive_rate", "intended_use_id", "limitations_id", "ethical_considerations_id", "test_metrics", "benchmark", "all_models", "generated_at")
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    DATASET_NAME_FIELD_NUMBER: _ClassVar[int]
    TOTAL_ROWS_FIELD_NUMBER: _ClassVar[int]
    TRAIN_ROWS_FIELD_NUMBER: _ClassVar[int]
    VAL_ROWS_FIELD_NUMBER: _ClassVar[int]
    TEST_ROWS_FIELD_NUMBER: _ClassVar[int]
    POSITIVE_RATE_FIELD_NUMBER: _ClassVar[int]
    INTENDED_USE_ID_FIELD_NUMBER: _ClassVar[int]
    LIMITATIONS_ID_FIELD_NUMBER: _ClassVar[int]
    ETHICAL_CONSIDERATIONS_ID_FIELD_NUMBER: _ClassVar[int]
    TEST_METRICS_FIELD_NUMBER: _ClassVar[int]
    BENCHMARK_FIELD_NUMBER: _ClassVar[int]
    ALL_MODELS_FIELD_NUMBER: _ClassVar[int]
    GENERATED_AT_FIELD_NUMBER: _ClassVar[int]
    model_version: str
    model_name: str
    dataset_name: str
    total_rows: int
    train_rows: int
    val_rows: int
    test_rows: int
    positive_rate: float
    intended_use_id: str
    limitations_id: _containers.RepeatedScalarFieldContainer[str]
    ethical_considerations_id: _containers.RepeatedScalarFieldContainer[str]
    test_metrics: EvaluationMetrics
    benchmark: ModelBenchmark
    all_models: _containers.RepeatedCompositeFieldContainer[ModelSummary]
    generated_at: str
    def __init__(self, model_version: _Optional[str] = ..., model_name: _Optional[str] = ..., dataset_name: _Optional[str] = ..., total_rows: _Optional[int] = ..., train_rows: _Optional[int] = ..., val_rows: _Optional[int] = ..., test_rows: _Optional[int] = ..., positive_rate: _Optional[float] = ..., intended_use_id: _Optional[str] = ..., limitations_id: _Optional[_Iterable[str]] = ..., ethical_considerations_id: _Optional[_Iterable[str]] = ..., test_metrics: _Optional[_Union[EvaluationMetrics, _Mapping]] = ..., benchmark: _Optional[_Union[ModelBenchmark, _Mapping]] = ..., all_models: _Optional[_Iterable[_Union[ModelSummary, _Mapping]]] = ..., generated_at: _Optional[str] = ...) -> None: ...

class GroupFairnessMetric(_message.Message):
    __slots__ = ("attribute", "group_label", "sample_count", "positive_label_rate", "selection_rate", "true_positive_rate", "false_positive_rate", "equal_opportunity_gap", "meets_threshold")
    ATTRIBUTE_FIELD_NUMBER: _ClassVar[int]
    GROUP_LABEL_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_COUNT_FIELD_NUMBER: _ClassVar[int]
    POSITIVE_LABEL_RATE_FIELD_NUMBER: _ClassVar[int]
    SELECTION_RATE_FIELD_NUMBER: _ClassVar[int]
    TRUE_POSITIVE_RATE_FIELD_NUMBER: _ClassVar[int]
    FALSE_POSITIVE_RATE_FIELD_NUMBER: _ClassVar[int]
    EQUAL_OPPORTUNITY_GAP_FIELD_NUMBER: _ClassVar[int]
    MEETS_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    attribute: str
    group_label: str
    sample_count: int
    positive_label_rate: float
    selection_rate: float
    true_positive_rate: float
    false_positive_rate: float
    equal_opportunity_gap: float
    meets_threshold: bool
    def __init__(self, attribute: _Optional[str] = ..., group_label: _Optional[str] = ..., sample_count: _Optional[int] = ..., positive_label_rate: _Optional[float] = ..., selection_rate: _Optional[float] = ..., true_positive_rate: _Optional[float] = ..., false_positive_rate: _Optional[float] = ..., equal_opportunity_gap: _Optional[float] = ..., meets_threshold: _Optional[bool] = ...) -> None: ...

class ProxyCorrelation(_message.Message):
    __slots__ = ("sensitive_attribute", "feature_name", "feature_label_id", "correlation", "risk_level")
    SENSITIVE_ATTRIBUTE_FIELD_NUMBER: _ClassVar[int]
    FEATURE_NAME_FIELD_NUMBER: _ClassVar[int]
    FEATURE_LABEL_ID_FIELD_NUMBER: _ClassVar[int]
    CORRELATION_FIELD_NUMBER: _ClassVar[int]
    RISK_LEVEL_FIELD_NUMBER: _ClassVar[int]
    sensitive_attribute: str
    feature_name: str
    feature_label_id: str
    correlation: float
    risk_level: str
    def __init__(self, sensitive_attribute: _Optional[str] = ..., feature_name: _Optional[str] = ..., feature_label_id: _Optional[str] = ..., correlation: _Optional[float] = ..., risk_level: _Optional[str] = ...) -> None: ...

class FairnessAuditRequest(_message.Message):
    __slots__ = ("model_version", "compare_with_version")
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    COMPARE_WITH_VERSION_FIELD_NUMBER: _ClassVar[int]
    model_version: str
    compare_with_version: str
    def __init__(self, model_version: _Optional[str] = ..., compare_with_version: _Optional[str] = ...) -> None: ...

class FairnessAuditResponse(_message.Message):
    __slots__ = ("model_version", "overall_recall", "max_equal_opportunity_gap", "max_subgroup_recall_drop", "fairness_gate_passed", "gate_reason_id", "group_metrics", "proxy_correlations", "evaluated_at")
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    OVERALL_RECALL_FIELD_NUMBER: _ClassVar[int]
    MAX_EQUAL_OPPORTUNITY_GAP_FIELD_NUMBER: _ClassVar[int]
    MAX_SUBGROUP_RECALL_DROP_FIELD_NUMBER: _ClassVar[int]
    FAIRNESS_GATE_PASSED_FIELD_NUMBER: _ClassVar[int]
    GATE_REASON_ID_FIELD_NUMBER: _ClassVar[int]
    GROUP_METRICS_FIELD_NUMBER: _ClassVar[int]
    PROXY_CORRELATIONS_FIELD_NUMBER: _ClassVar[int]
    EVALUATED_AT_FIELD_NUMBER: _ClassVar[int]
    model_version: str
    overall_recall: float
    max_equal_opportunity_gap: float
    max_subgroup_recall_drop: float
    fairness_gate_passed: bool
    gate_reason_id: str
    group_metrics: _containers.RepeatedCompositeFieldContainer[GroupFairnessMetric]
    proxy_correlations: _containers.RepeatedCompositeFieldContainer[ProxyCorrelation]
    evaluated_at: str
    def __init__(self, model_version: _Optional[str] = ..., overall_recall: _Optional[float] = ..., max_equal_opportunity_gap: _Optional[float] = ..., max_subgroup_recall_drop: _Optional[float] = ..., fairness_gate_passed: _Optional[bool] = ..., gate_reason_id: _Optional[str] = ..., group_metrics: _Optional[_Iterable[_Union[GroupFairnessMetric, _Mapping]]] = ..., proxy_correlations: _Optional[_Iterable[_Union[ProxyCorrelation, _Mapping]]] = ..., evaluated_at: _Optional[str] = ...) -> None: ...

class FeatureDrift(_message.Message):
    __slots__ = ("feature_name", "label_id", "psi", "baseline_mean", "current_mean", "status")
    FEATURE_NAME_FIELD_NUMBER: _ClassVar[int]
    LABEL_ID_FIELD_NUMBER: _ClassVar[int]
    PSI_FIELD_NUMBER: _ClassVar[int]
    BASELINE_MEAN_FIELD_NUMBER: _ClassVar[int]
    CURRENT_MEAN_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    feature_name: str
    label_id: str
    psi: float
    baseline_mean: float
    current_mean: float
    status: DriftStatus
    def __init__(self, feature_name: _Optional[str] = ..., label_id: _Optional[str] = ..., psi: _Optional[float] = ..., baseline_mean: _Optional[float] = ..., current_mean: _Optional[float] = ..., status: _Optional[_Union[DriftStatus, str]] = ...) -> None: ...

class DriftRequest(_message.Message):
    __slots__ = ("scenario", "samples", "delayed_label_default_rate")
    SCENARIO_FIELD_NUMBER: _ClassVar[int]
    SAMPLES_FIELD_NUMBER: _ClassVar[int]
    DELAYED_LABEL_DEFAULT_RATE_FIELD_NUMBER: _ClassVar[int]
    scenario: str
    samples: _containers.RepeatedCompositeFieldContainer[CreditFeatures]
    delayed_label_default_rate: float
    def __init__(self, scenario: _Optional[str] = ..., samples: _Optional[_Iterable[_Union[CreditFeatures, _Mapping]]] = ..., delayed_label_default_rate: _Optional[float] = ...) -> None: ...

class DriftResponse(_message.Message):
    __slots__ = ("snapshot_id", "scenario", "model_version", "overall_psi", "score_drift_psi", "status", "diagnosis_id", "recommended_action_id", "retrain_recommended", "sample_count", "feature_drifts", "evaluated_at")
    SNAPSHOT_ID_FIELD_NUMBER: _ClassVar[int]
    SCENARIO_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    OVERALL_PSI_FIELD_NUMBER: _ClassVar[int]
    SCORE_DRIFT_PSI_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    DIAGNOSIS_ID_FIELD_NUMBER: _ClassVar[int]
    RECOMMENDED_ACTION_ID_FIELD_NUMBER: _ClassVar[int]
    RETRAIN_RECOMMENDED_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_COUNT_FIELD_NUMBER: _ClassVar[int]
    FEATURE_DRIFTS_FIELD_NUMBER: _ClassVar[int]
    EVALUATED_AT_FIELD_NUMBER: _ClassVar[int]
    snapshot_id: str
    scenario: str
    model_version: str
    overall_psi: float
    score_drift_psi: float
    status: DriftStatus
    diagnosis_id: str
    recommended_action_id: str
    retrain_recommended: bool
    sample_count: int
    feature_drifts: _containers.RepeatedCompositeFieldContainer[FeatureDrift]
    evaluated_at: str
    def __init__(self, snapshot_id: _Optional[str] = ..., scenario: _Optional[str] = ..., model_version: _Optional[str] = ..., overall_psi: _Optional[float] = ..., score_drift_psi: _Optional[float] = ..., status: _Optional[_Union[DriftStatus, str]] = ..., diagnosis_id: _Optional[str] = ..., recommended_action_id: _Optional[str] = ..., retrain_recommended: _Optional[bool] = ..., sample_count: _Optional[int] = ..., feature_drifts: _Optional[_Iterable[_Union[FeatureDrift, _Mapping]]] = ..., evaluated_at: _Optional[str] = ...) -> None: ...

class RetrainRequest(_message.Message):
    __slots__ = ("triggered_by", "reason", "scenario", "architecture")
    TRIGGERED_BY_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    SCENARIO_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    triggered_by: str
    reason: str
    scenario: str
    architecture: str
    def __init__(self, triggered_by: _Optional[str] = ..., reason: _Optional[str] = ..., scenario: _Optional[str] = ..., architecture: _Optional[str] = ...) -> None: ...

class RetrainResponse(_message.Message):
    __slots__ = ("job_id", "state", "message")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    state: RetrainState
    message: str
    def __init__(self, job_id: _Optional[str] = ..., state: _Optional[_Union[RetrainState, str]] = ..., message: _Optional[str] = ...) -> None: ...

class RetrainStatusRequest(_message.Message):
    __slots__ = ("job_id",)
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    def __init__(self, job_id: _Optional[str] = ...) -> None: ...

class RetrainStatusResponse(_message.Message):
    __slots__ = ("job_id", "state", "progress_percent", "stage_message", "candidate_version", "candidate_metrics", "champion_metrics", "fairness_gate_passed", "error_message", "updated_at")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    PROGRESS_PERCENT_FIELD_NUMBER: _ClassVar[int]
    STAGE_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    CANDIDATE_VERSION_FIELD_NUMBER: _ClassVar[int]
    CANDIDATE_METRICS_FIELD_NUMBER: _ClassVar[int]
    CHAMPION_METRICS_FIELD_NUMBER: _ClassVar[int]
    FAIRNESS_GATE_PASSED_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    UPDATED_AT_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    state: RetrainState
    progress_percent: int
    stage_message: str
    candidate_version: str
    candidate_metrics: EvaluationMetrics
    champion_metrics: EvaluationMetrics
    fairness_gate_passed: bool
    error_message: str
    updated_at: str
    def __init__(self, job_id: _Optional[str] = ..., state: _Optional[_Union[RetrainState, str]] = ..., progress_percent: _Optional[int] = ..., stage_message: _Optional[str] = ..., candidate_version: _Optional[str] = ..., candidate_metrics: _Optional[_Union[EvaluationMetrics, _Mapping]] = ..., champion_metrics: _Optional[_Union[EvaluationMetrics, _Mapping]] = ..., fairness_gate_passed: _Optional[bool] = ..., error_message: _Optional[str] = ..., updated_at: _Optional[str] = ...) -> None: ...

class PromoteRequest(_message.Message):
    __slots__ = ("target_version", "requested_by", "force_override", "override_reason")
    TARGET_VERSION_FIELD_NUMBER: _ClassVar[int]
    REQUESTED_BY_FIELD_NUMBER: _ClassVar[int]
    FORCE_OVERRIDE_FIELD_NUMBER: _ClassVar[int]
    OVERRIDE_REASON_FIELD_NUMBER: _ClassVar[int]
    target_version: str
    requested_by: str
    force_override: bool
    override_reason: str
    def __init__(self, target_version: _Optional[str] = ..., requested_by: _Optional[str] = ..., force_override: _Optional[bool] = ..., override_reason: _Optional[str] = ...) -> None: ...

class PromoteResponse(_message.Message):
    __slots__ = ("promoted", "previous_champion", "new_champion", "fairness_gate_passed", "message")
    PROMOTED_FIELD_NUMBER: _ClassVar[int]
    PREVIOUS_CHAMPION_FIELD_NUMBER: _ClassVar[int]
    NEW_CHAMPION_FIELD_NUMBER: _ClassVar[int]
    FAIRNESS_GATE_PASSED_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    promoted: bool
    previous_champion: str
    new_champion: str
    fairness_gate_passed: bool
    message: str
    def __init__(self, promoted: _Optional[bool] = ..., previous_champion: _Optional[str] = ..., new_champion: _Optional[str] = ..., fairness_gate_passed: _Optional[bool] = ..., message: _Optional[str] = ...) -> None: ...

class RollbackRequest(_message.Message):
    __slots__ = ("target_version", "requested_by", "reason")
    TARGET_VERSION_FIELD_NUMBER: _ClassVar[int]
    REQUESTED_BY_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    target_version: str
    requested_by: str
    reason: str
    def __init__(self, target_version: _Optional[str] = ..., requested_by: _Optional[str] = ..., reason: _Optional[str] = ...) -> None: ...

class RollbackResponse(_message.Message):
    __slots__ = ("rolled_back", "previous_champion", "active_champion", "message")
    ROLLED_BACK_FIELD_NUMBER: _ClassVar[int]
    PREVIOUS_CHAMPION_FIELD_NUMBER: _ClassVar[int]
    ACTIVE_CHAMPION_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    rolled_back: bool
    previous_champion: str
    active_champion: str
    message: str
    def __init__(self, rolled_back: _Optional[bool] = ..., previous_champion: _Optional[str] = ..., active_champion: _Optional[str] = ..., message: _Optional[str] = ...) -> None: ...
