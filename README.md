# crystal-ml-engine

Microservice Python *ML Compute Plane* untuk **CRYSTAL.AI** (pelatihan model UCI, ekspor ONNX Runtime, server gRPC, *explainability* SHAP berbahasa Indonesia, audit *fairness* dan variabel proksi, deteksi *drift* PSI, serta *worker* pelatihan ulang asinkron).

## Prasyarat
- Python 3.11 sampai 3.13 dan `uv`
- Stub gRPC yang di-generate dari repositori saudara `crystal-proto`

## Perintah Utama (Sprint 1)
```powershell
uv sync
uv run python -m crystal_ml.data.dataset
uv run python -m crystal_ml.pipeline.train
uv run python -m crystal_ml.pipeline.export_onnx
uv run python -m crystal_ml.pipeline.benchmark
uv run pytest -v
```
