PYTHON ?= python
export PYTHONPATH := $(CURDIR):$(PYTHONPATH)
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1
export MPLBACKEND := Agg
export ML_THREADS ?= 2
export RADAR_CHECK_DIR ?= $(CURDIR)/reports/recheck
CHECKS := tests/test_core.py tests/test_notebooks.py tests/compare_charts.py tests/check_browser.py tests/spark_parity.py tests/local_papermill.py tests/reproduce.py

.PHONY: up update test lint report notebooks notebooks-check browser-check build spark-check compare
up:
	docker compose --profile frontend run --rm --build --no-deps frontend
	docker compose up -d --build

update:
	docker compose --profile frontend run --rm --build --no-deps frontend
	docker compose restart api

lint:
	$(PYTHON) -m ruff check --config ruff.analytics.toml utils/analytics $(CHECKS)
	$(PYTHON) -m black --check --config pyproject.analytics.toml utils/analytics $(CHECKS)
	$(PYTHON) -m mypy --config-file pyproject.analytics.toml utils/analytics

test:
	$(PYTHON) -m pytest -q tests/test_core.py --cov=utils.analytics.core --cov=utils.analytics.models --cov=utils.analytics.source --cov=utils.analytics.pipeline --cov-report=term-missing --cov-fail-under=80

report:
	$(PYTHON) -m utils.analytics.pipeline

notebooks:
	$(PYTHON) tests/test_notebooks.py

notebooks-check:
	$(PYTHON) -m pytest -q -s tests/test_notebooks.py
	$(MAKE) compare

compare:
	RADAR_ANALYTICS_MODE=synthetic $(PYTHON) tests/compare_charts.py
	RADAR_ANALYTICS_MODE=synthetic $(PYTHON) tests/reproduce.py

spark-check:
	RADAR_ANALYTICS_MODE=synthetic $(PYTHON) tests/spark_parity.py

build:
	cd frontend && npm ci && npm run build

browser-check:
	RADAR_ANALYTICS_MODE=synthetic $(PYTHON) tests/check_browser.py
