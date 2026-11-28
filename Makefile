COMPOSE ?= docker compose
COMPOSE_FILE ?= docker-compose.yaml
HOST_UID ?= $(shell id -u)
HOST_GID ?= $(shell id -g)

.PHONY: setup install build-dataset demo-artifacts demo-dashboard infra-up \
	infra-down infra-status infra-logs superset-logs db-shell db-tables \
	load-dashboard refresh-dashboard db-bootstrap migrate-up migrate-down migrate-status migrate-validate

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

demo-dashboard: demo-artifacts
	$(MAKE) load-dashboard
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
	$(COMPOSE) -f $(COMPOSE_FILE) exec postgres \
		psql -U cashback -d cashback -c '\\dt dashboard.*'

load-dashboard: install
	HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) \
		$(COMPOSE) -f $(COMPOSE_FILE) --profile tools run --rm \
		tools python scripts/load_dashboard_data.py

# Создаёт базу метаданных Superset, если её ещё нет.
db-bootstrap:
	$(COMPOSE) -f $(COMPOSE_FILE) exec -T postgres \
		psql -X -v ON_ERROR_STOP=1 -U cashback -d cashback \
		-f /docker-entrypoint-initdb.d/001-create-superset-db.sql

migrate-up migrate-down migrate-status:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm migrate $(@:migrate-%=%)

migrate-validate:
	$(COMPOSE) -f $(COMPOSE_FILE) run --rm --no-deps migrate validate
