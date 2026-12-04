# Reproducible build: pinned base image, pinned uv, frozen lockfile (hashes verified).
FROM python:3.12.14-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

# 1) dependencies only (cached layer); --frozen fails the build if uv.lock is stale
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) the engine itself
COPY src ./src
COPY data ./data
COPY README.md ./
RUN uv sync --frozen --no-dev --no-editable

# ---- test image: dev dependencies + full suite (make test) --------------------
FROM base AS test
RUN uv sync --frozen --no-editable
COPY tests ./tests
CMD ["/app/.venv/bin/pytest", "-p", "no:cacheprovider"]

# ---- runtime image (default target, last stage) -------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown engine /app/out
USER engine
ENTRYPOINT ["/app/.venv/bin/bondengine"]
CMD ["run", "--out", "/app/out"]
