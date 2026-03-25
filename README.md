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

This project includes comprehensive test suites using pytest. Tests cover unit tests for utilities, data generation, anomaly detection algorithms, and end-to-end integration tests.

### Install Test Dependencies

```bash
# Option 1: Install pytest and pytest-cov directly
pip install pytest pytest-cov

# Option 2: Install all development dependencies (recommended)
pip install -e ".[dev]"
```

### Run Tests with pytest

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_utils.py
pytest tests/test_data_generator.py
pytest tests/test_detect_anomalies.py
pytest tests/test_end_to_end.py

# Run specific test class
pytest tests/test_utils.py::TestCleanFunction

# Run specific test method
pytest tests/test_utils.py::TestCleanFunction::test_remove_duplicates_by_tx_id

# Run tests in parallel (requires pytest-xdist)
pip install pytest-xdist
pytest -n auto
```

### Quick Test with run_tests.sh

A convenience script is provided for local testing:

```bash
# Make the script executable (first time only)
chmod +x run_tests.sh

# Run all tests
./run_tests.sh

# Run with coverage report
./run_tests.sh --coverage

# Run with verbose output
./run_tests.sh --verbose

# Run including slow tests
./run_tests.sh --slow

# Run tests in parallel
./run_tests.sh --parallel
```

### Generate Coverage Reports

```bash
# Terminal coverage report
pytest --cov=src --cov=data --cov-report=term-missing

# HTML coverage report (view in browser)
pytest --cov=src --cov=data --cov-report=html
open htmlcov/index.html  # macOS
# or
start htmlcov/index.html  # Windows

# XML coverage report (for CI/CD)
pytest --cov=src --cov=data --cov-report=xml

# Combined report using the script
./run_tests.sh --coverage
```

### Test Structure

```
tests/
├── conftest.py              # pytest fixtures and configuration
├── test_utils.py            # Unit tests for utility functions
├── test_data_generator.py   # Tests for synthetic data generation
├── test_detect_anomalies.py # Tests for anomaly detection algorithms
├── test_end_to_end.py       # Integration and CLI tests
└── fixtures/                # Test data files
    ├── tiny_transactions.csv
    ├── known_anomalies.csv
    └── sample_transactions.csv
```

### Test Markers

| Marker | Description | Command |
|--------|-------------|---------|
| `unit` | Unit tests | `pytest -m unit` |
| `integration` | Integration tests | `pytest -m integration` |
| `slow` | Slow-running tests | `pytest -m slow` |

Exclude slow tests: `pytest -m "not slow"`
