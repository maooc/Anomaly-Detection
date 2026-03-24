# 使用官方 Python 基础镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量，确保 Python 输出直接发送到终端而不缓冲
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# 安装系统依赖（matplotlib 需要的字体和图形库）
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libfreetype6-dev \
        libpng-dev \
        fontconfig \
        && \
    rm -rf /var/lib/apt/lists/*

# 复制 requirements.txt 并安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目源码
COPY src/ /app/src/
COPY data/generate_transactions.py /app/data/

# 设置 PYTHONPATH 以便正确导入模块
ENV PYTHONPATH=/app/src:$PYTHONPATH

# 创建数据和输出目录（作为挂载点）
RUN mkdir -p /app/data /app/outputs

# 声明卷，用于持久化数据和输出
VOLUME ["/app/data", "/app/outputs"]

# 设置默认入口点脚本（可以同时执行数据生成和检测）
COPY <<'EOF' /app/entrypoint.sh
#!/bin/bash
set -e

# 默认参数
GENERATE_DATA=${GENERATE_DATA:-true}
START_DATE=${START_DATE:-2023-01-01}
END_DATE=${END_DATE:-2024-12-31}
SEED=${SEED:-42}
N_CUSTOMERS=${N_CUSTOMERS:-500}
CONTAMINATION=${CONTAMINATION:-0.02}

echo "=== Anomaly Detection Pipeline ==="
echo ""

# 如果需要生成数据或者数据文件不存在
if [ "$GENERATE_DATA" = "true" ] || [ ! -f "/app/data/transactions.csv" ]; then
    echo "1/2 Generating transaction data..."
    python /app/data/generate_transactions.py \
        --start "$START_DATE" \
        --end "$END_DATE" \
        --seed "$SEED" \
        --n-customers "$N_CUSTOMERS" \
        --out /app/data/transactions.csv
    echo ""
fi

# 运行异常检测
echo "2/2 Running anomaly detection..."
python /app/src/detect_anomalies.py \
    --input /app/data/transactions.csv \
    --outdir /app/outputs \
    --contamination "$CONTAMINATION"

echo ""
echo "=== Pipeline completed successfully! ==="
echo "Outputs are available in the outputs directory."
EOF

RUN chmod +x /app/entrypoint.sh

# 设置默认命令
ENTRYPOINT ["/app/entrypoint.sh"]
