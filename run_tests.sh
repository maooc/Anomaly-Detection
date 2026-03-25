#!/bin/bash
# run_tests.sh - Script to run tests for the Anomaly Detection project

set -e  # Exit on error

PROJECT_ROOT=$(dirname "$0")
cd "$PROJECT_ROOT"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}    Anomaly Detection Test Runner      ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

command_exists() {
    command -v "$1" >/dev/null 2>&1
}

if ! command_exists python3 && ! command_exists python; then
    echo -e "${RED}Error: Python is not installed or not in PATH${NC}"
    exit 1
fi

if command_exists python3; then
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

if [ -d "venv" ]; then
    echo -e "${YELLOW}Found virtual environment, activating...${NC}"
    source venv/bin/activate
fi

if ! $PYTHON_CMD -c "import pytest" 2>/dev/null; then
    echo -e "${YELLOW}pytest not found. Installing test dependencies...${NC}"
    $PYTHON_CMD -m pip install -e ".[test]" 2>/dev/null || $PYTHON_CMD -m pip install pytest pytest-cov
fi

echo ""
echo -e "${BLUE}Test options:${NC}"
echo -e "  ${GREEN}1${NC}) Run all tests"
echo -e "  ${GREEN}2${NC}) Run unit tests only"
echo -e "  ${GREEN}3${NC}) Run integration tests only"
echo -e "  ${GREEN}4${NC}) Run end-to-end tests only"
echo -e "  ${GREEN}5${NC}) Run tests with coverage report"
echo -e "  ${GREEN}6${NC}) Run tests and generate HTML coverage report"
echo -e "  ${GREEN}7${NC}) Quick test (skip slow tests)"
echo ""

read -p "Please enter your choice [1]: " choice
choice=${choice:-1}

echo ""
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}        Running Tests...               ${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

case $choice in
    1)
        echo -e "${YELLOW}Running all tests...${NC}"
        $PYTHON_CMD -m pytest tests/ -v
        ;;
    2)
        echo -e "${YELLOW}Running unit tests only...${NC}"
        $PYTHON_CMD -m pytest tests/ -v -k "not integration and not end_to_end"
        ;;
    3)
        echo -e "${YELLOW}Running integration tests only...${NC}"
        $PYTHON_CMD -m pytest tests/ -v -k "integration"
        ;;
    4)
        echo -e "${YELLOW}Running end-to-end tests only...${NC}"
        $PYTHON_CMD -m pytest tests/ -v -k "end_to_end"
        ;;
    5)
        echo -e "${YELLOW}Running tests with coverage report...${NC}"
        $PYTHON_CMD -m pytest tests/ -v --cov=src --cov=data --cov-report=term-missing
        ;;
    6)
        echo -e "${YELLOW}Running tests and generating HTML coverage report...${NC}"
        $PYTHON_CMD -m pytest tests/ -v --cov=src --cov=data --cov-report=html:htmlcov
        echo ""
        echo -e "${GREEN}HTML coverage report generated at: htmlcov/index.html${NC}"
        ;;
    7)
        echo -e "${YELLOW}Running quick test (skipping slow tests)...${NC}"
        $PYTHON_CMD -m pytest tests/ -v --tb=short -q -k "not slow"
        ;;
    *)
        echo -e "${RED}Invalid choice! Running all tests instead...${NC}"
        $PYTHON_CMD -m pytest tests/ -v
        ;;
esac

TEST_EXIT_CODE=$?

echo ""
echo -e "${BLUE}========================================${NC}"
if [ $TEST_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}        All tests passed!              ${NC}"
else
    echo -e "${RED}        Some tests failed!             ${NC}"
fi
echo -e "${BLUE}========================================${NC}"

exit $TEST_EXIT_CODE
