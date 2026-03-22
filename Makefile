# 护理预警哨兵 Makefile

.PHONY: install test lint mypy run-sample clean help

# 默认目标
help:
	@echo "护理预警哨兵 (Nursing Vital Signal Monitor)"
	@echo ""
	@echo "可用目标:"
	@echo "  install      安装依赖"
	@echo "  test         运行所有测试"
	@echo "  lint         运行代码检查"
	@echo "  mypy         运行类型检查"
	@echo "  run-sample   运行示例分析"
	@echo "  clean        清理构建产物和缓存"
	@echo ""

# 安装依赖
install:
	pip install -r requirements.txt

# 运行测试
test:
	pytest tests/ -v --cov=src --cov-report=term-missing

# 代码检查
lint:
	@echo "运行 ruff 代码检查..."
	ruff check src/ tests/ || true

# 类型检查
mypy:
	mypy src/ --ignore-missing-imports

# 运行示例分析
run-sample: install
	python -m src.main --input data/nursing_records_sample.csv --patient-id P001 --format md --no-llm

# 清理构建产物
clean:
	rm -rf __pycache__/
	rm -rf src/__pycache__/
	rm -rf tests/__pycache__/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf logs/*.log 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name "*.pyo" -delete 2>/dev/null || true
	find . -name "*.tmp" -delete 2>/dev/null || true
	find . -name "*.temp" -delete 2>/dev/null || true
	find . -name "*.log" -delete 2>/dev/null || true
	rm -rf data/*.csv 2>/dev/null || true
	rm -rf outputs/ 2>/dev/null || true
	@echo "清理完成"
