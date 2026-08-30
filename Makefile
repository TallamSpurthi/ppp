.PHONY: install lint format test clean experiments figures tables paper

install:
	pip install -e ".[all]"

lint:
	ruff check src/ scripts/ tests/
	ruff format --check src/ scripts/ tests/

format:
	ruff check --fix src/ scripts/ tests/
	ruff format src/ scripts/ tests/

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf dist/ build/ *.egg-info/

experiments:
	python scripts/run_experiments.py --config configs/default.yaml

figures:
	python scripts/generate_paper_figures.py

tables:
	python scripts/generate_paper_tables.py

paper: experiments figures tables
