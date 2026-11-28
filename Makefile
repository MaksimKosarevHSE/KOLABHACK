COMPOSE ?= docker compose
COMPOSE_FILE ?= docker-compose.yaml
PYTHON ?= .venv/bin/python3
DATA_DIR ?= data
RUNS_DIR ?= runs
ARTIFACTS_DIR ?= artifacts
DEMO_ARTIFACTS_DIR ?= $(RUNS_DIR)/dashboard-demo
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
.PHONY: help start install test run-segmentation run-uplift run-all build-artifacts check-artifacts \
	setup infra-up infra-down infra-status infra-logs superset-logs db-shell db-tables db-bootstrap \
	migrate-up migrate-down migrate-status migrate-validate load-dashboard import-dashboard \
	build-dashboard refresh-dashboard demo-artifacts demo-dashboard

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
	@echo "make build-dashboard  Применить миграции и обновить дашборд Superset"
	@echo "make demo-dashboard   Сгенерировать и загрузить синтетические данные"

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

setup: install infra-up

infra-up:
	$(COMPOSE) -f $(COMPOSE_FILE) up -d --build

infra-down:
	$(COMPOSE) -f $(COMPOSE_FILE) down --remove-orphans

infra-status:
	$(COMPOSE) -f $(COMPOSE_FILE) ps

infra-logs:
	$(COMPOSE) -f $(COMPOSE_FILE) logs -f postgres superset

superset-logs:
	$(COMPOSE) -f $(COMPOSE_FILE) logs -f superset superset-init

db-shell:
	$(COMPOSE) -f $(COMPOSE_FILE) exec postgres psql -U cashback -d cashback

db-tables:
	$(COMPOSE) -f $(COMPOSE_FILE) exec -T postgres psql -U cashback -d cashback -c '\dt dashboard.*'

db-bootstrap:
	$(COMPOSE) -f $(COMPOSE_FILE) exec -T postgres \
		psql -X -v ON_ERROR_STOP=1 -U cashback -d cashback -f /docker-entrypoint-initdb.d/001-create-superset-db.sql

migrate-up migrate-down migrate-status:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm migrate $(@:migrate-%=%)

migrate-validate:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm --no-deps migrate validate

load-dashboard:
	$(PYTHON) -m full_pipeline --data "$(DATA_DIR)" --artifacts "$(ARTIFACTS_DIR)" --check-dashboard
	$(MAKE) import-dashboard

import-dashboard: migrate-up
	@set -a; . configs/env/local/database.env; set +a; ARTIFACTS_DIR="$(ARTIFACTS_DIR)" $(PYTHON) -m dashboard.load

build-dashboard: migrate-up
	@set -a; . configs/env/docker/superset.env; set +a; SUPERSET_URL="$(SUPERSET_URL)" SUPERSET_USER="$$SUPERSET_ADMIN_USERNAME" SUPERSET_PASS="$$SUPERSET_ADMIN_PASSWORD" $(PYTHON) -m dashboard.build

refresh-dashboard: build-dashboard

demo-artifacts:
	ARTIFACTS_DIR="$(DEMO_ARTIFACTS_DIR)" $(PYTHON) -m dashboard.demo

demo-dashboard: demo-artifacts
	$(MAKE) import-dashboard ARTIFACTS_DIR="$(DEMO_ARTIFACTS_DIR)"
	$(MAKE) build-dashboard
