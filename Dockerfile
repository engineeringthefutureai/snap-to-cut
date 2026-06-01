FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        potrace \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir ".[dev]"

COPY app/       app/
COPY frames/    frames/
COPY static/    static/
COPY scripts/   scripts/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
