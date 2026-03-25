#!/bin/bash

set -e

echo "========================================"
echo "Running Anomaly Detection Test Suite"
echo "========================================"

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python -m venv .venv
fi

source .venv/bin/activate

echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
pip install -q pytest pytest-cov

echo ""
echo "Running tests..."
echo ""

pytest tests/ -v --tb=short

echo ""
echo "========================================"
echo "All tests completed!"
echo "========================================"
