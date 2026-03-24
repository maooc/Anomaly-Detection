FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ ./data/
COPY src/ ./src/
COPY entrypoint.sh .

RUN mkdir -p /app/data /app/outputs && chmod +x entrypoint.sh

VOLUME ["/app/data", "/app/outputs"]

ENTRYPOINT ["./entrypoint.sh"]
