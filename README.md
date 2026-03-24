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

## Quick Start with Docker (Recommended)

Use Docker to run the entire pipeline with a single command, no local Python setup required!

```bash
# Build image and run full pipeline (generate data + detect anomalies)
docker compose up --build

# Or use Docker directly
docker build -t anomaly-detection .
docker run -v ./data:/app/data -v ./outputs:/app/outputs anomaly-detection
```

Results will be in:
- `outputs/anomalies.csv` – flagged anomalies with scores
- `outputs/fig_amount_time.png` – time-series visualization
- `outputs/fig_amount_hist.png` – distribution histogram

See [Docker Deployment](#docker-deployment) for more options.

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

## Data Schema
| column      | description                      |
|-------------|----------------------------------|
| tx_id       | unique transaction ID            |
| date        | timestamp (daily resolution)     |
| customer_id | customer identifier              |
| category    | product category                 |
| amount      | transaction amount (float)       |

---

## Docker Deployment

The project includes full Docker support for reproducible execution without local Python setup.

### Available Commands

```bash
# 1. One-click build and run (recommended)
docker compose up --build

# 2. Build image only
docker build -t anomaly-detection .

# 3. Run with default settings
docker run -v ./data:/app/data -v ./outputs:/app/outputs anomaly-detection

# 4. Run with custom parameters (environment variables)
docker run \
  -v ./data:/app/data \
  -v ./outputs:/app/outputs \
  -e START_DATE=2024-01-01 \
  -e END_DATE=2024-06-30 \
  -e N_CUSTOMERS=1000 \
  -e CONTAMINATION=0.05 \
  anomaly-detection

# 5. Skip data generation (use existing transactions.csv)
docker run \
  -v ./data:/app/data \
  -v ./outputs:/app/outputs \
  -e GENERATE_DATA=false \
  anomaly-detection

# 6. Run custom command (e.g., only detect anomalies)
docker run \
  -v ./data:/app/data \
  -v ./outputs:/app/outputs \
  --entrypoint python \
  anomaly-detection \
  src/detect_anomalies.py --input /app/data/transactions.csv --outdir /app/outputs --contamination 0.02
```

### Configuration Options

| Environment Variable | Default | Description |
|----------------------|---------|-------------|
| `GENERATE_DATA` | `true` | Set to `false` to skip data generation (use existing file) |
| `START_DATE` | `2023-01-01` | Start date for synthetic data |
| `END_DATE` | `2024-12-31` | End date for synthetic data |
| `SEED` | `42` | Random seed for reproducibility |
| `N_CUSTOMERS` | `500` | Number of unique customers |
| `CONTAMINATION` | `0.02` | Expected anomaly rate (0.01-0.1) |

### Volumes

- `/app/data` - Input directory (contains/generates `transactions.csv`)
- `/app/outputs` - Output directory (contains reports and figures)

### Using Docker Compose

Edit `docker-compose.yml` to customize environment variables, then run:

```bash
# Start pipeline
docker compose up

# Force rebuild and start
docker compose up --build

# Run in background
docker compose up -d

# View logs
docker compose logs -f
```
