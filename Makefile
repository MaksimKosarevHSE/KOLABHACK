COMPOSE ?= docker compose
COMPOSE_FILE ?= docker-compose.yaml
HOST_UID ?= $(shell id -u)
HOST_GID ?= $(shell id -g)
ARTIFACTS_DIR ?= artifacts
DEMO_ARTIFACTS_DIR ?= runs/dashboard-demo

PYTHON ?= .venv/bin/python3
DATA_DIR ?= data
RUNS_DIR ?= runs
RUN ?=
OUT ?= $(RUN)/predicted_segments.parquet
RUN_ARGS ?=
export MPLCONFIGDIR ?= /tmp/kolabhack-mpl
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: help install run rerun predict test
.PHONY: setup tools-build demo-artifacts demo-dashboard infra-up \
	infra-down infra-status infra-logs superset-logs db-shell db-tables \
	load-dashboard refresh-dashboard db-bootstrap migrate-up migrate-down migrate-status migrate-validate

help:
	@echo "make install                 Install Python dependencies into .venv"
	@echo "make run                     Build 2024 features and train k=6 from raw Parquet"
	@echo "make rerun RUN=runs/<id>     Retrain from a verified previous run"
	@echo "make predict RUN=runs/<id>   Assign segments using a saved model"
	@echo "make test                    Run the test suite"
	@echo "make setup                   Build dashboard tools and start PostgreSQL and Superset"
	@echo "make load-dashboard          Load the ML artifacts into PostgreSQL"
	@echo "make refresh-dashboard       Apply migrations and publish the dashboard in Superset"
	@echo "make demo-dashboard          Generate and load synthetic data from runs/dashboard-demo"
	@echo "Optional: RUN_ARGS='--k-min 2 --k-max 20' or OUT=path/to/output.parquet"

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) -m segmentation run --source raw --data-dir "$(DATA_DIR)" --output-root "$(RUNS_DIR)" $(RUN_ARGS)

rerun:
	@test -n "$(RUN)" || { echo "Set RUN=runs/<id>" >&2; exit 2; }
	$(PYTHON) -m segmentation run --source verified --input-run "$(RUN)" --data-dir "$(DATA_DIR)" --output-root "$(RUNS_DIR)" $(RUN_ARGS)

predict:
	@test -n "$(RUN)" || { echo "Set RUN=runs/<id>" >&2; exit 2; }
	$(PYTHON) -m segmentation predict --model "$(RUN)/fitted_pipeline.joblib" --features "$(RUN)/client_features_2024.parquet" --out "$(OUT)"

test:
	$(PYTHON) -m pytest tests -q

setup: tools-build infra-up

tools-build:
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools build tools

demo-artifacts: tools-build
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools run --rm --no-deps \
		-e ARTIFACTS_DIR="$(DEMO_ARTIFACTS_DIR)" tools python scripts/generate_demo_artifacts.py

demo-dashboard: demo-artifacts
	$(MAKE) load-dashboard ARTIFACTS_DIR="$(DEMO_ARTIFACTS_DIR)"
	$(MAKE) refresh-dashboard

refresh-dashboard: migrate-up
	@if ! $(COMPOSE) -f $(COMPOSE_FILE) exec -T superset \
		curl -fsS http://127.0.0.1:8088/health >/dev/null 2>&1; then \
		$(COMPOSE) -f $(COMPOSE_FILE) up -d --wait --wait-timeout 120 superset; \
	fi
	@$(COMPOSE) -f $(COMPOSE_FILE) exec -T superset sh -ec ' \
		export SUPERSET_URL=http://127.0.0.1:8088 \
			SUPERSET_USER="$$SUPERSET_ADMIN_USERNAME" \
			SUPERSET_PASS="$$SUPERSET_ADMIN_PASSWORD"; \
		exec python -' < scripts/build_superset_dashboard.py

infra-up:
	COMPOSE_PARALLEL_LIMIT=1 $(COMPOSE) -f $(COMPOSE_FILE) up -d --build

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
	$(COMPOSE) -f $(COMPOSE_FILE) exec -T postgres \
		psql -U cashback -d cashback -c '\dt dashboard.*'

load-dashboard: tools-build
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools run --rm \
		-e ARTIFACTS_DIR="$(ARTIFACTS_DIR)" tools python scripts/load_dashboard_data.py

# Создаёт базу метаданных Superset, если её ещё нет.
db-bootstrap:
	$(COMPOSE) -f $(COMPOSE_FILE) exec -T postgres \
		psql -X -v ON_ERROR_STOP=1 -U cashback -d cashback \
		-f /docker-entrypoint-initdb.d/001-create-superset-db.sql

migrate-up migrate-down migrate-status:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm migrate $(@:migrate-%=%)

migrate-validate:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm --no-deps migrate validate
