# Anomaly Detection (Transactions & Sales)
Anomaly detection in synthetic transaction and sales data with Python. Generates realistic data, injects unusual events, and applies Isolation Forest, Local Outlier Factor, and Z-score methods to detect outliers. Produces anomaly reports and visualizations for portfolio-ready demonstration of data science skills.

Detect anomalies in synthetic transaction data using Isolation Forest, Local Outlier Factor (LOF), and a Z-score baseline. The project generates data, injects anomalies, runs detectors, and exports flagged rows and charts for audit.

---

## Features
- Synthetic transaction generator with anomalies (bursts, extreme purchases, negative/zero entries)
- Multi-model detection: Isolation Forest, LOF, Z-score
- Unified anomaly report with model votes and severity score
- Clean visualizations: time-series spikes and amount distribution
- Reproducible scripts with deterministic seeding

---

## Project Structure
```
anomaly-detection/
├─ README.md
├─ LICENSE
├─ requirements.txt
├─ Dockerfile
├─ docker-compose.yml
├─ docker-entrypoint.sh
├─ .dockerignore
├─ data/
│  └─ generate_transactions.py
├─ src/
│  ├─ detect_anomalies.py
│  └─ utils.py
└─ outputs/
   └─ figures & reports
```

---

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Generate Synthetic Data
```bash
python data/generate_transactions.py --start 2023-01-01 --end 2024-12-31 --seed 42 --n-customers 500 --out data/transactions.csv
```

---

## Run Anomaly Detection
```bash
python src/detect_anomalies.py --input data/transactions.csv --outdir outputs --contamination 0.02
```

**Outputs**
- `outputs/anomalies.csv` – flagged rows with anomaly scores & model votes  
- `outputs/fig_amount_time.png` – transaction amounts over time with spikes  
- `outputs/fig_amount_hist.png` – amount distribution histogram  

---

## Sample Results

### Transaction Amount Distribution
Shows most transactions are small (0–300 units). A few very large amounts (thousands) appear as outliers.

<img width="1280" height="640" alt="fig_amount_hist" src="https://github.com/user-attachments/assets/3aa896cc-9b3a-4a69-b96d-c20feaaaed2c" />

---

### Transaction Amounts Over Time
Transactions are generally stable, but occasional spikes (extreme purchases or errors) appear and are flagged as anomalies.

<img width="1920" height="640" alt="fig_amount_time" src="https://github.com/user-attachments/assets/fba4e248-dcf6-4c62-9e96-94d607fa5a88" />

---

## Docker Usage

### Quick Start (Recommended)

使用 Docker Compose 一键构建并运行完整流程：

```bash
docker-compose up --build
```

这将自动执行：
1. 构建 Docker 镜像
2. 生成合成交易数据
3. 运行异常检测算法
4. 输出结果保存到 `./outputs/` 目录

### 手动 Docker 命令

**构建镜像：**
```bash
docker build -t anomaly-detection:latest .
```

**运行完整流程（生成数据 + 异常检测）：**
```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  anomaly-detection:latest
```

**仅生成数据：**
```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  anomaly-detection:latest generate
```

**仅运行异常检测：**
```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  anomaly-detection:latest detect
```

**自定义参数运行：**
```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  -e DATA_START=2022-01-01 \
  -e DATA_END=2023-12-31 \
  -e DATA_SEED=123 \
  -e DATA_N_CUSTOMERS=1000 \
  -e CONTAMINATION=0.05 \
  anomaly-detection:latest
```

**进入容器交互式 Shell：**
```bash
docker run --rm -it \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  anomaly-detection:latest bash
```

### 环境变量配置

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `DATA_START` | 2023-01-01 | 数据生成起始日期 |
| `DATA_END` | 2024-12-31 | 数据生成结束日期 |
| `DATA_SEED` | 42 | 随机种子 |
| `DATA_N_CUSTOMERS` | 500 | 客户数量 |
| `CONTAMINATION` | 0.02 | 异常比例 |
| `DATA_FILE` | data/transactions.csv | 输入数据文件路径 |
| `OUTDIR` | outputs | 输出目录路径 |

### 数据持久化

- `./data/` - 挂载到容器的 `/app/data`，用于存放输入数据和生成的交易数据
- `./outputs/` - 挂载到容器的 `/app/outputs`，用于存放异常检测结果和可视化图表

---

## Data Schema
| column      | description                      |
|-------------|----------------------------------|
| tx_id       | unique transaction ID            |
| date        | timestamp (daily resolution)     |
| customer_id | customer identifier              |
| category    | product category                 |
| amount      | transaction amount (float)       |
