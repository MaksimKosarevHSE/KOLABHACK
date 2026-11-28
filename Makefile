PYTHON ?= .venv/bin/python3
DATA_DIR ?= data
RUNS_DIR ?= runs
ARTIFACTS_DIR ?= artifacts
OBJECTIVE ?= profit
SEGMENTATION_RUN ?=
UPLIFT_DIR ?=
SUPERSET_URL ?= http://localhost:8088

export MPLCONFIGDIR ?= /tmp/kolabhack-mpl
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export POLARS_MAX_THREADS := 2

.DEFAULT_GOAL := help
.PHONY: help start install test run-segmentation run-uplift run-all build-artifacts check-artifacts infra-up infra-down load-dashboard build-dashboard

help:
	@echo "make start            Установить зависимости, рассчитать данные и запустить дашборд"
	@echo "make install          Установить зависимости Python"
	@echo "make test             Запустить тесты"
	@echo "make run-segmentation Запустить пайплайн сегментации"
	@echo "make run-uplift       Запустить пайплайн uplift (нужен SEGMENTATION_RUN)"
	@echo "make run-all          Запустить оба пайплайна и собрать итоговые файлы"
	@echo "make build-artifacts  Собрать файлы из SEGMENTATION_RUN и UPLIFT_DIR"
	@echo "make check-artifacts  Проверить готовые файлы без обучения"
	@echo "make infra-up         Запустить PostgreSQL и Superset"
	@echo "make infra-down       Остановить PostgreSQL и Superset"
	@echo "make load-dashboard   Загрузить проверенные файлы в PostgreSQL"
	@echo "make build-dashboard  Создать или обновить дашборд Superset"

start:
	$(MAKE) install
	$(MAKE) run-all
	$(MAKE) infra-up
	$(MAKE) load-dashboard
	@for attempt in $$(seq 1 60); do \
		if curl --silent --fail "$(SUPERSET_URL)/health" >/dev/null; then break; fi; \
		sleep 2; \
	done; \
	curl --silent --show-error --fail "$(SUPERSET_URL)/health" >/dev/null || { echo "Superset не стал доступен по $(SUPERSET_URL)" >&2; exit 1; }
	$(MAKE) build-dashboard
	@echo "Дашборд: $(SUPERSET_URL)/superset/dashboard/personal-cashback/"

install:
	@if ! $(PYTHON) -m pip --version >/dev/null 2>&1; then \
		python3 -m venv .venv || { echo "Для создания .venv установите системный пакет python3-venv" >&2; exit 1; }; \
	fi
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest tests -q

run-segmentation:
	$(PYTHON) -m segmentation_pipeline run --source raw --data-dir "$(DATA_DIR)" --output-root "$(RUNS_DIR)/segmentation"

run-uplift:
	@test -n "$(SEGMENTATION_RUN)" || { echo "Укажите SEGMENTATION_RUN=runs/segmentation/<run_id>" >&2; exit 2; }
	$(PYTHON) -m uplift_pipeline --data "$(DATA_DIR)" --segmentation-run "$(SEGMENTATION_RUN)" --runs-dir "$(RUNS_DIR)"

run-all:
	$(PYTHON) -m full_pipeline --data "$(DATA_DIR)" --artifacts "$(ARTIFACTS_DIR)" --runs-dir "$(RUNS_DIR)" --objective "$(OBJECTIVE)"

build-artifacts:
	@test -n "$(SEGMENTATION_RUN)" || { echo "Укажите SEGMENTATION_RUN=runs/segmentation/<run_id>" >&2; exit 2; }
	@test -n "$(UPLIFT_DIR)" || { echo "Укажите UPLIFT_DIR=runs/uplift-<run_id>/results" >&2; exit 2; }
	$(PYTHON) -m full_pipeline.artifacts --data "$(DATA_DIR)" --segmentation-run "$(SEGMENTATION_RUN)" --uplift-dir "$(UPLIFT_DIR)" --artifacts "$(ARTIFACTS_DIR)" --objective "$(OBJECTIVE)"

check-artifacts:
	$(PYTHON) -m full_pipeline --data "$(DATA_DIR)" --artifacts "$(ARTIFACTS_DIR)" --check-only

infra-up:
	docker compose up -d --build

infra-down:
	docker compose down

load-dashboard: check-artifacts
	@set -a; . configs/env/local/database.env; set +a; ARTIFACTS_DIR="$(ARTIFACTS_DIR)" $(PYTHON) -m dashboard.load

build-dashboard:
	@set -a; . configs/env/docker/superset.env; set +a; SUPERSET_URL="$(SUPERSET_URL)" SUPERSET_USER="$$SUPERSET_ADMIN_USERNAME" SUPERSET_PASS="$$SUPERSET_ADMIN_PASSWORD" $(PYTHON) -m dashboard.build
