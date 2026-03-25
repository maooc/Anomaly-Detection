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
├─ requirements-test.txt
├─ pytest.ini
├─ run_tests.sh
├─ data/
│  └─ generate_transactions.py
├─ src/
│  ├─ detect_anomalies.py
│  └─ utils.py
├─ tests/
│  ├─ conftest.py
│  ├─ test_utils.py
│  ├─ test_data_generator.py
│  ├─ test_detect_anomalies.py
│  ├─ test_end_to_end.py
│  └─ fixtures/
│     └─ tiny_transactions.csv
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

## Data Schema
| column      | description                      |
|-------------|----------------------------------|
| tx_id       | unique transaction ID            |
| date        | timestamp (daily resolution)     |
| customer_id | customer identifier              |
| category    | product category                 |
| amount      | transaction amount (float)       |

---

## Testing

### Install Test Dependencies
```bash
pip install -r requirements-test.txt
```

Or install directly:
```bash
pip install pytest pytest-cov
```

### Run Tests
**Run all tests:**
```bash
pytest tests/ -v
```

**Run specific test file:**
```bash
pytest tests/test_utils.py -v
pytest tests/test_data_generator.py -v
pytest tests/test_detect_anomalies.py -v
pytest tests/test_end_to_end.py -v
```

**Run with coverage report:**
```bash
pytest tests/ --cov=src --cov=data --cov-report=html
```
This generates an HTML coverage report in `htmlcov/` directory.

**Run tests matching a pattern:**
```bash
pytest tests/ -k "iso" -v
pytest tests/ -k "lof" -v
```

### Quick Test Script
Use the provided shell script for quick local testing:
```bash
chmod +x run_tests.sh
./run_tests.sh
```

### Test Coverage
The test suite includes:
- **Unit Tests**: Test individual functions in `utils.py`, data generation, and detection logic
- **Integration Tests**: Test the full pipeline from data generation to anomaly detection
- **Model Tests**: Validate Isolation Forest, LOF, and Z-score algorithm outputs
- **Edge Cases**: Test with small datasets and single customers
