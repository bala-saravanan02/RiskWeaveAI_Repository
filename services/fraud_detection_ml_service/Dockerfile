
# ------------------------------------------------------------
# Stage 1: Builder
# ------------------------------------------------------------
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

# Copy the pinned uv executables into the Python builder.
COPY --from=ghcr.io/astral-sh/uv:0.12.2@sha256:069a51314a7bb6031777a9273205fe1b0b19e914ef418207d1338b268df641dd /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Copy project metadata and source.
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

# Install locked production dependencies and the package.
# --no-editable ensures the installed package does not depend
# on the source directory being present in the runtime image.
RUN uv sync --frozen --no-dev --no-editable


# ------------------------------------------------------------
# Stage 2: Runtime
# ------------------------------------------------------------
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create an unprivileged runtime user.
RUN groupadd --system app && \
    useradd --system --gid app --create-home app

# Copy the fully installed virtual environment.
COPY --from=builder --chown=app:app /app/.venv /app/.venv

USER app:app

# Runtime command and health check will be introduced
# after the application bootstrap and health interfaces exist.
