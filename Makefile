PYTHON ?= python3
VENV_DIR ?= .venv
COMPOSE ?= docker compose
COMPOSE_FILE ?= docker-compose.yaml

.PHONY: setup install build-dataset infra-up infra-down infra-status \
	infra-logs superset-logs db-shell db-tables load-dashboard \
	db-bootstrap migrate-up migrate-down migrate-status migrate-validate

setup: install infra-up

$(VENV_DIR)/.installed: requirements.txt data/requirements.txt
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip
	$(VENV_DIR)/bin/pip install -r requirements.txt
	touch $(VENV_DIR)/.installed

install: $(VENV_DIR)/.installed

build-dataset: install
	$(VENV_DIR)/bin/python build_dataset.py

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
	$(COMPOSE) -f $(COMPOSE_FILE) exec postgres \
		psql -U cashback -d cashback -c '\\dt dashboard.*'

load-dashboard: install
	@set -a; \
	. configs/env/local/database.env; \
	set +a; \
	$(VENV_DIR)/bin/python scripts/load_dashboard_data.py

# Создаёт базу метаданных Superset, если её ещё нет.
db-bootstrap:
	$(COMPOSE) -f $(COMPOSE_FILE) exec -T postgres \
		psql -X -v ON_ERROR_STOP=1 -U cashback -d cashback \
		-f /docker-entrypoint-initdb.d/001-create-superset-db.sql

migrate-up migrate-down migrate-status:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm migrate $(@:migrate-%=%)

migrate-validate:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm --no-deps migrate validate
