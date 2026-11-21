FROM python:3.12-slim

WORKDIR /app

RUN useradd -m -u 1000 appuser

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . && mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

EXPOSE 8100

CMD ["uvicorn", "llm_gateway.app:app", "--host", "0.0.0.0", "--port", "8100"]
