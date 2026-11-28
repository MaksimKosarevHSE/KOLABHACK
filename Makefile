COMPOSE ?= docker compose
COMPOSE_FILE ?= docker-compose.yaml
HOST_UID ?= $(shell id -u)
HOST_GID ?= $(shell id -g)

.PHONY: setup install build-dataset demo-artifacts demo-dashboard infra-up \
	infra-down infra-status infra-logs superset-logs db-shell db-tables \
	load-dashboard

setup: install infra-up

install:
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools build tools

build-dataset: install
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools run --rm --no-deps \
		tools python build_dataset.py


demo-artifacts: install
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools run --rm --no-deps \
		tools python scripts/generate_demo_artifacts.py

demo-dashboard: demo-artifacts load-dashboard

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
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools run --rm \
		tools python scripts/load_dashboard_data.py
