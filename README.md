# crystal-ml-engine

Microservice Python *ML Compute Plane* untuk **CRYSTAL.AI** (pelatihan model UCI, ekspor ONNX Runtime, server gRPC, *explainability* SHAP berbahasa Indonesia, audit *fairness* dan variabel proksi, deteksi *drift* PSI, serta *worker* pelatihan ulang asinkron).

## Prasyarat
- Python 3.11 sampai 3.13 dan `uv`
- Stub gRPC yang di-generate dari repositori saudara `crystal-proto`

## Pipeline Data & Model (Sprint 1)
```powershell
uv sync
uv run python -m crystal_ml.data.dataset
uv run python -m crystal_ml.pipeline.train
uv run python -m crystal_ml.pipeline.export_onnx
uv run python -m crystal_ml.pipeline.benchmark
```

## Server gRPC, Audit Fairness & Pengujian (Sprint 2)
```powershell
# Menjalankan audit fairness awal
uv run python -m crystal_ml.fairness.audit

# Menjalankan server gRPC (default port 50051, atur lewat env GRPC_PORT)
uv run python -m crystal_ml.server.grpc_server

# Menjalankan seluruh unit dan integration test (Sprint 1 + Sprint 2)
uv run pytest -v
```

## RPC Tersedia (`CreditRiskService`)
`Health`, `Score`, `BatchScore`, `GetModelCard`, `GetFairnessAudit`, `AnalyzeDrift`, `TriggerRetrain`, `GetRetrainStatus`, `PromoteModel`, `RollbackModel`.
