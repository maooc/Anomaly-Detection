#!/bin/bash
set -e

DATA_DIR="${DATA_DIR:-/app/data}"
OUTPUT_DIR="${OUTPUT_DIR:-/app/outputs}"
TRANSACTIONS_FILE="${TRANSACTIONS_FILE:-${DATA_DIR}/transactions.csv}"

GEN_START="${GEN_START:-2023-01-01}"
GEN_END="${GEN_END:-2024-12-31}"
GEN_SEED="${GEN_SEED:-42}"
GEN_N_CUSTOMERS="${GEN_N_CUSTOMERS:-500}"

DETECT_CONTAMINATION="${DETECT_CONTAMINATION:-0.02}"

generate_data() {
    echo "[INFO] Generating synthetic transaction data..."
    echo "       Start: ${GEN_START}, End: ${GEN_END}"
    echo "       Seed: ${GEN_SEED}, Customers: ${GEN_N_CUSTOMERS}"
    echo "       Output: ${TRANSACTIONS_FILE}"
    python data/generate_transactions.py \
        --start "${GEN_START}" \
        --end "${GEN_END}" \
        --seed "${GEN_SEED}" \
        --n-customers "${GEN_N_CUSTOMERS}" \
        --out "${TRANSACTIONS_FILE}"
}

run_detection() {
    echo "[INFO] Running anomaly detection..."
    echo "       Input: ${TRANSACTIONS_FILE}"
    echo "       Output: ${OUTPUT_DIR}"
    echo "       Contamination: ${DETECT_CONTAMINATION}"
    python src/detect_anomalies.py \
        --input "${TRANSACTIONS_FILE}" \
        --outdir "${OUTPUT_DIR}" \
        --contamination "${DETECT_CONTAMINATION}"
}

show_help() {
    echo "Anomaly Detection Container"
    echo ""
    echo "Usage: docker run anomaly-detection [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  all        Run full pipeline: generate data + detect anomalies (default)"
    echo "  generate   Generate synthetic transaction data only"
    echo "  detect     Run anomaly detection only (requires existing data)"
    echo "  help       Show this help message"
    echo ""
    echo "Environment Variables:"
    echo "  Data Generation:"
    echo "    GEN_START        Start date (default: 2023-01-01)"
    echo "    GEN_END          End date (default: 2024-12-31)"
    echo "    GEN_SEED         Random seed (default: 42)"
    echo "    GEN_N_CUSTOMERS  Number of customers (default: 500)"
    echo ""
    echo "  Anomaly Detection:"
    echo "    DETECT_CONTAMINATION  Contamination rate (default: 0.02)"
    echo ""
    echo "  Paths:"
    echo "    DATA_DIR         Data directory (default: /app/data)"
    echo "    OUTPUT_DIR       Output directory (default: /app/outputs)"
    echo "    TRANSACTIONS_FILE  Input file path (default: \${DATA_DIR}/transactions.csv)"
    echo ""
    echo "Examples:"
    echo "  docker compose up"
    echo "  docker compose run anomaly-detection generate"
    echo "  docker run -e GEN_START=2024-01-01 -e GEN_END=2024-06-30 anomaly-detection all"
}

case "${1:-}" in
    generate)
        generate_data
        ;;
    detect)
        run_detection
        ;;
    all|"")
        generate_data
        run_detection
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        exec "$@"
        ;;
esac
