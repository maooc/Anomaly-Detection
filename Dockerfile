FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ data/
COPY src/ src/
COPY docker-entrypoint.sh .
RUN chmod +x docker-entrypoint.sh

RUN mkdir -p data outputs

ENV PYTHONUNBUFFERED=1
ENV DATA_START=2023-01-01
ENV DATA_END=2024-12-31
ENV DATA_SEED=42
ENV DATA_N_CUSTOMERS=500
ENV CONTAMINATION=0.02

VOLUME ["/app/data", "/app/outputs"]

ENTRYPOINT ["./docker-entrypoint.sh"]
CMD ["all"]
