# The inference API, on CPU. The fitted model is derived from HEST-1k, so it is
# mounted at run time and never part of the image. See README.md.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim
COPY --from=uv /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# Dependencies first, so that a code change does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --no-cache

RUN useradd --create-home app && mkdir /cache && chown app /cache
USER app
ENV PATH=/app/.venv/bin:$PATH HF_HOME=/cache MODEL_PATH=/model/model.npz
EXPOSE 8000
CMD ["uvicorn", "hest_expression.api:app", "--host", "0.0.0.0", "--port", "8000"]
