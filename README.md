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

### Option 1: Local Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

### Option 2: Docker (Recommended)

**Prerequisites:** Docker and Docker Compose installed.

#### Quick Start

```bash
docker compose up --build
```

This will:
1. Build the Docker image
2. Generate synthetic transaction data
3. Run anomaly detection
4. Save outputs to `./outputs/` directory

#### Available Commands

```bash
# Run full pipeline (generate + detect)
docker compose up

# Run full pipeline (alternative)
docker compose run anomaly-detection all

# Generate data only
docker compose run anomaly-detection generate

# Run detection only (requires existing data/transactions.csv)
docker compose run anomaly-detection detect

# Show help
docker compose run anomaly-detection help
```

#### Environment Variables

Configure data generation and detection parameters via environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `GEN_START` | Data start date | `2023-01-01` |
| `GEN_END` | Data end date | `2024-12-31` |
| `GEN_SEED` | Random seed for reproducibility | `42` |
| `GEN_N_CUSTOMERS` | Number of customers | `500` |
| `DETECT_CONTAMINATION` | Anomaly contamination rate | `0.02` |

**Usage Examples:**

```bash
# Custom date range
GEN_START=2024-01-01 GEN_END=2024-06-30 docker compose up

# More customers, higher contamination rate
GEN_N_CUSTOMERS=1000 DETECT_CONTAMINATION=0.05 docker compose up

# Using .env file (create .env in project root)
echo "GEN_START=2024-01-01" > .env
echo "GEN_END=2024-12-31" >> .env
docker compose up
```

#### Volume Mounts

| Host Path | Container Path | Purpose |
|-----------|----------------|---------|
| `./data` | `/app/data` | Input data directory |
| `./outputs` | `/app/outputs` | Output results directory |

#### Advanced Usage

```bash
# Build image only (no run)
docker build -t anomaly-detection .

# Run with custom parameters via docker run
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  -e GEN_START=2024-01-01 \
  -e GEN_END=2024-06-30 \
  -e GEN_N_CUSTOMERS=1000 \
  anomaly-detection all

# Use existing data file for detection only
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/outputs:/app/outputs \
  -e TRANSACTIONS_FILE=/app/data/transactions.csv \
  anomaly-detection detect

# Execute custom Python command
docker run --rm \
  -v $(pwd)/data:/app/data \
  anomaly-detection python data/generate_transactions.py \
  --start 2024-01-01 --end 2024-06-30 --out /app/data/custom.csv
```

#### Output Files

After running, check `./outputs/` directory:
- `anomalies.csv` – Flagged rows with anomaly scores & model votes
- `fig_amount_time.png` – Transaction amounts over time
- `fig_amount_hist.png` – Amount distribution histogram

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

## Data Schema
| column      | description                      |
|-------------|----------------------------------|
| tx_id       | unique transaction ID            |
| date        | timestamp (daily resolution)     |
| customer_id | customer identifier              |
| category    | product category                 |
| amount      | transaction amount (float)       |
