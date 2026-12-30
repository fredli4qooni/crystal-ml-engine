# Stage 1: build virtual environment using uv
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Stage 2: non-root runtime image
FROM python:3.12-slim AS runtime

RUN groupadd --gid 1000 crystal && \
    useradd --uid 1000 --gid crystal --shell /usr/sbin/nologin --create-home crystal

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    GRPC_PORT=50051

COPY --from=builder --chown=crystal:crystal /app/.venv /app/.venv
COPY --chown=crystal:crystal src ./src
COPY --chown=crystal:crystal artifacts ./artifacts
COPY --chown=crystal:crystal data/processed ./data/processed

USER crystal
EXPOSE 50051

CMD ["python", "-m", "crystal_ml.server.grpc_server"]
