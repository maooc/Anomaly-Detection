#!/bin/bash

# Anomaly Detection Project - Test Runner Script
# 用于本地快速运行所有测试

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Anomaly Detection Test Suite${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# 检查 Python 环境
if ! command -v python &> /dev/null; then
    echo -e "${RED}Error: Python not found${NC}"
    exit 1
fi

echo -e "${BLUE}Python version:${NC}"
python --version
echo ""

# 检查虚拟环境
if [[ -z "${VIRTUAL_ENV}" ]]; then
    echo -e "${YELLOW}Warning: No virtual environment detected${NC}"
    echo -e "${YELLOW}Consider activating your virtual environment first${NC}"
    echo ""
fi

# 安装测试依赖（如果需要）
echo -e "${BLUE}Checking test dependencies...${NC}"
pip install -q pytest pytest-cov 2>/dev/null || true
echo -e "${GREEN}Dependencies ready${NC}"
echo ""

# 解析命令行参数
RUN_SLOW=false
RUN_COVERAGE=false
RUN_VERBOSE=false
PARALLEL=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --slow)
            RUN_SLOW=true
            shift
            ;;
        --coverage)
            RUN_COVERAGE=true
            shift
            ;;
        --verbose|-v)
            RUN_VERBOSE=true
            shift
            ;;
        --parallel|-p)
            PARALLEL=true
            shift
            ;;
        --help|-h)
            echo "Usage: ./run_tests.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --slow       Include slow tests"
            echo "  --coverage   Generate coverage report"
            echo "  --verbose    Verbose output"
            echo "  --parallel   Run tests in parallel"
            echo "  --help       Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./run_tests.sh                    # Run all tests"
            echo "  ./run_tests.sh --coverage         # Run with coverage"
            echo "  ./run_tests.sh --slow --coverage  # Run all tests including slow ones with coverage"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# 构建 pytest 命令
PYTEST_ARGS="-v"

if [[ "$RUN_VERBOSE" == true ]]; then
    PYTEST_ARGS="-vv --tb=long"
fi

if [[ "$PARALLEL" == true ]]; then
    pip install -q pytest-xdist 2>/dev/null || true
    PYTEST_ARGS="$PYTEST_ARGS -n auto"
fi

if [[ "$RUN_SLOW" == false ]]; then
    PYTEST_ARGS="$PYTEST_ARGS -m 'not slow'"
fi

# 运行测试
echo -e "${BLUE}Running tests...${NC}"
echo -e "${YELLOW}Command: pytest $PYTEST_ARGS${NC}"
echo ""

if [[ "$RUN_COVERAGE" == true ]]; then
    echo -e "${BLUE}Running tests with coverage...${NC}"
    python -m pytest $PYTEST_ARGS \
        --cov=src \
        --cov=data \
        --cov-report=term-missing \
        --cov-report=html:htmlcov \
        --cov-report=xml:coverage.xml \
        tests/
    
    echo ""
    echo -e "${GREEN}Coverage report generated:${NC}"
    echo -e "  - HTML: ${YELLOW}htmlcov/index.html${NC}"
    echo -e "  - XML:  ${YELLOW}coverage.xml${NC}"
else
    python -m pytest $PYTEST_ARGS tests/
fi

TEST_EXIT_CODE=$?

echo ""
echo -e "${BLUE}========================================${NC}"

if [[ $TEST_EXIT_CODE -eq 0 ]]; then
    echo -e "${GREEN}  All tests passed!${NC}"
else
    echo -e "${RED}  Some tests failed!${NC}"
fi

echo -e "${BLUE}========================================${NC}"

exit $TEST_EXIT_CODE
