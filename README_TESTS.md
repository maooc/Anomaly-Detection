# 测试说明

本文档说明如何运行项目的自动化测试。

## 安装测试依赖

```bash
# 方式1: 使用 pip 安装测试依赖
pip install pytest pytest-cov

# 方式2: 使用 pyproject.toml 安装所有开发依赖
pip install -e ".[dev]"
```

## 运行测试

### 快速运行所有测试

```bash
# 使用提供的脚本
./run_tests.sh

# 或者使用 pytest 直接运行
pytest
```

### 运行特定测试文件

```bash
# 仅运行 utils 测试
pytest tests/test_utils.py

# 仅运行数据生成器测试
pytest tests/test_data_generator.py

# 仅运行异常检测测试
pytest tests/test_detect_anomalies.py

# 仅运行端到端集成测试
pytest tests/test_end_to_end.py
```

### 运行特定测试类或方法

```bash
# 运行特定测试类
pytest tests/test_utils.py::TestCleanFunction

# 运行特定测试方法
pytest tests/test_utils.py::TestCleanFunction::test_remove_duplicates_by_tx_id
```

### 高级选项

```bash
# 显示详细输出
pytest -v

# 显示更详细的输出
pytest -vv

# 包含慢速测试
pytest --slow

# 并行运行测试（需要 pytest-xdist）
pip install pytest-xdist
pytest -n auto

# 仅运行单元测试（排除集成测试）
pytest -m unit

# 仅运行集成测试
pytest -m integration

# 排除慢速测试
pytest -m "not slow"
```

## 生成覆盖率报告

### 命令行覆盖率报告

```bash
# 使用脚本
./run_tests.sh --coverage

# 或者使用 pytest
pytest --cov=src --cov=data --cov-report=term-missing
```

### HTML 覆盖率报告

```bash
# 生成 HTML 报告
pytest --cov=src --cov=data --cov-report=html

# 查看报告
open htmlcov/index.html
```

### XML 覆盖率报告（用于 CI/CD）

```bash
pytest --cov=src --cov=data --cov-report=xml
```

## 测试结构

```
tests/
├── __init__.py                  # 测试包初始化
├── conftest.py                  # pytest fixtures 配置
├── test_utils.py                # utils.py 单元测试
├── test_data_generator.py       # 数据生成器单元测试
├── test_detect_anomalies.py     # 异常检测单元测试
├── test_end_to_end.py           # 端到端集成测试
└── fixtures/                    # 测试数据
    ├── __init__.py
    ├── tiny_sample.py           # fixture 生成器
    ├── tiny_transactions.csv    # 小型测试数据
    ├── known_anomalies.csv      # 包含已知异常的数据
    └── sample_transactions.csv  # 示例交易数据
```

## 测试分类

| 标记 | 说明 | 运行方式 |
|------|------|----------|
| `unit` | 单元测试 | `pytest -m unit` |
| `integration` | 集成测试 | `pytest -m integration` |
| `slow` | 慢速测试 | `pytest -m slow` 或 `./run_tests.sh --slow` |

## 脚本选项

`run_tests.sh` 支持以下选项：

```bash
./run_tests.sh --help

# 选项说明
--slow       # 包含慢速测试
--coverage   # 生成覆盖率报告
--verbose    # 详细输出
--parallel   # 并行运行
```

## 持续集成

在 CI 环境中运行测试的推荐命令：

```bash
# 安装依赖
pip install -r requirements.txt
pip install pytest pytest-cov

# 运行测试并生成覆盖率报告
pytest --cov=src --cov=data --cov-report=xml --cov-report=term-missing

# 或者使用脚本
./run_tests.sh --coverage
```

## 编写新测试

1. 在 `tests/` 目录下创建新的测试文件，命名为 `test_*.py`
2. 使用 pytest fixtures 共享测试数据（参考 `conftest.py`）
3. 使用标记分类测试：
   ```python
   import pytest

   @pytest.mark.unit
   def test_something():
       pass

   @pytest.mark.slow
   def test_heavy_computation():
       pass
   ```

## 故障排除

### 导入错误

如果遇到导入错误，确保：
1. 在项目根目录运行测试
2. 已安装所有依赖：`pip install -r requirements.txt`

### 权限问题

如果 `run_tests.sh` 无法执行：
```bash
chmod +x run_tests.sh
```

### 虚拟环境

建议在虚拟环境中运行测试：
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows
pip install -r requirements.txt
pip install pytest pytest-cov
```
