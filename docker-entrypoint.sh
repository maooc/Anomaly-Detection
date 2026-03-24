#!/bin/bash
set -e

DATA_FILE="${DATA_FILE:-data/transactions.csv}"
OUTDIR="${OUTDIR:-outputs}"

run_generate() {
    echo "[INFO] Generating synthetic transaction data..."
    python data/generate_transactions.py \
        --start "${DATA_START}" \
        --end "${DATA_END}" \
        --seed "${DATA_SEED}" \
        --n-customers "${DATA_N_CUSTOMERS}" \
        --out "${DATA_FILE}"
}

run_detect() {
    echo "[INFO] Running anomaly detection..."
    python src/detect_anomalies.py \
        --input "${DATA_FILE}" \
        --outdir "${OUTDIR}" \
        --contamination "${CONTAMINATION}"
}

case "${1:-all}" in
    generate)
        run_generate
        ;;
    detect)
        run_detect
        ;;
    all)
        run_generate
        run_detect
        ;;
    bash|sh)
        exec /bin/bash
        ;;
    *)
        echo "[INFO] Running custom command: $*"
        exec "$@"
        ;;
esac
