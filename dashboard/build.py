"""Создаёт дашборд «Персональный кешбэк» в Apache Superset.

Скрипт идемпотентный: datasets, метрики, графики и дашборд создаются,
если их ещё нет, и обновляются, если уже существуют. Источник данных —
таблицы и представления схемы ``dashboard`` в PostgreSQL (см. dashboard/load.py).

Запуск:
    python3 -m dashboard.build

Переменные окружения:
    SUPERSET_URL   по умолчанию http://localhost:8088
    SUPERSET_USER  по умолчанию admin
    SUPERSET_PASS  по умолчанию admin
"""

from __future__ import annotations

import json
import sys
from typing import Any

from dashboard.api import Superset
from dashboard.charts import chart_specs
from dashboard.config import (
    BANK_REVENUE_BREAKDOWNS,
    BANK_REVENUE_CHART,
    BASE_URL,
    BUDGET_LIMIT_CHART,
    BUDGET_USED_CHART,
    CASHBACK_PAYOUT_CHART,
    COLUMN_LABELS,
    DASHBOARD_DATABASE_URI,
    DASHBOARD_SLUG,
    DASHBOARD_TITLE,
    DATABASE_NAME,
    DATASET_TABLES,
    FILTERED_BUDGET_CHART,
    FILTERED_PROFIT_CHART,
    MONTHLY_FINANCES_CHART,
    MONTHLY_INCOME_LABEL,
    MONTHLY_SPEND_LABEL,
    PROFIT_BREAKDOWNS,
    PROFIT_LABEL,
    SCHEMA,
    TURNOVER_METRICS,
)
from dashboard.layout import DASHBOARD_CSS, build_position, layout_rows, native_filters


def ensure_database(api: Superset) -> int:
    for database in api.list("/api/v1/database/"):
        if database["database_name"] == DATABASE_NAME:
            return int(database["id"])
    payload = api.request(
        "POST",
        "/api/v1/database/",
        json={
            "database_name": DATABASE_NAME,
            "sqlalchemy_uri": DASHBOARD_DATABASE_URI,
            "expose_in_sqllab": True,
            "allow_run_async": False,
            "allow_ctas": False,
            "allow_cvas": False,
            "allow_dml": False,
        },
    )
    return int(payload["id"])


def ensure_dataset(api: Superset, database_id: int, table: str) -> int:
    for dataset in api.list("/api/v1/dataset/"):
        if dataset.get("table_name") == table:
            return int(dataset["id"])

    body: dict[str, Any] = {
        "database": database_id,
        "schema": SCHEMA,
        "table_name": table,
    }
    payload = api.request("POST", "/api/v1/dataset/", json=body)
    return int(payload["id"])


def dataset_detail(api: Superset, dataset_id: int) -> dict[str, Any]:
    payload = api.request(
        "GET", f"/api/v1/dataset/{dataset_id}", params={"q": "(keys:!(none))"}
    )
    return payload["result"]


def configure_dataset(
    api: Superset, dataset_id: int, table: str
) -> None:
    detail = dataset_detail(api, dataset_id)
    labels = COLUMN_LABELS.get(table, {})

    columns = []
    for column in detail.get("columns", []):
        columns.append(
            {
                "id": column["id"],
                "column_name": column["column_name"],
                "type": column.get("type"),
                "is_dttm": column.get("is_dttm", False),
                "filterable": column.get("filterable", True),
                "groupby": column.get("groupby", True),
                "expression": column.get("expression"),
                "verbose_name": labels.get(
                    column["column_name"], column.get("verbose_name")
                ),
            }
        )

    body: dict[str, Any] = {
        "table_name": detail["table_name"],
        "database_id": detail["database"]["id"],
        "schema": detail.get("schema"),
        "columns": columns,
    }
    api.request("PUT", f"/api/v1/dataset/{dataset_id}", json=body)


def ensure_chart(
    api: Superset,
    name: str,
    dataset_id: int,
    viz_type: str,
    params: dict[str, Any],
    existing: dict[str, int],
) -> int:
    params = {"datasource": f"{dataset_id}__table", **params, "viz_type": viz_type}
    body = {
        "slice_name": name,
        "viz_type": viz_type,
        "datasource_id": dataset_id,
        "datasource_type": "table",
        "params": json.dumps(params, ensure_ascii=False),
    }
    if name in existing:
        chart_id = existing[name]
        api.request("PUT", f"/api/v1/chart/{chart_id}", json=body)
        return chart_id
    payload = api.request("POST", "/api/v1/chart/", json=body)
    return int(payload["id"])


def ensure_dashboard(
    api: Superset,
    position: dict[str, Any],
    metadata: dict[str, Any],
) -> int:
    existing = {
        dashboard.get("slug"): int(dashboard["id"])
        for dashboard in api.list("/api/v1/dashboard/")
    }
    body = {
        "dashboard_title": DASHBOARD_TITLE,
        "slug": DASHBOARD_SLUG,
        "published": True,
        "css": DASHBOARD_CSS,
        "position_json": json.dumps(position, ensure_ascii=False),
        # ``positions`` внутри json_metadata заставляет Superset пересобрать
        # связь dashboard_slices. Без него графики создаются, но дашборд
        # показывает «no chart definition associated with this component».
        "json_metadata": json.dumps(
            {**metadata, "positions": position}, ensure_ascii=False
        ),
    }
    dashboard_id = existing.get(DASHBOARD_SLUG)
    if dashboard_id is None:
        payload = api.request("POST", "/api/v1/dashboard/", json=body)
        dashboard_id = int(payload["id"])
    # Superset связывает графики с дашбордом при обновлении, в том числе после создания.
    api.request("PUT", f"/api/v1/dashboard/{dashboard_id}", json=body)
    return dashboard_id


def main() -> int:
    api = Superset()
    database_id = ensure_database(api)
    print(f"database: {DATABASE_NAME} (id={database_id})")

    datasets: dict[str, int] = {}
    for table in DATASET_TABLES:
        dataset_id = ensure_dataset(api, database_id, table)
        configure_dataset(api, dataset_id, table)
        datasets[table] = dataset_id
        print(f"dataset: {table} (id={dataset_id})")

    existing_charts = {
        chart["slice_name"]: int(chart["id"])
        for chart in api.list("/api/v1/chart/")
    }
    renamed_charts = {
        "Расходы и средний чек": MONTHLY_FINANCES_CHART,
        "Доступный бюджет": BUDGET_LIMIT_CHART,
        "Использованный бюджет": BUDGET_USED_CHART,
        "Бюджет выборки": FILTERED_BUDGET_CHART,
        "Прибыль по фильтрам": FILTERED_PROFIT_CHART,
        "Прогноз выплат кешбэка": CASHBACK_PAYOUT_CHART,
        "Доход по категориям": "Доход банка по категориям",
        "Доход по сегментам": "Доход банка по сегментам",
    }
    for previous_name, new_name in renamed_charts.items():
        if previous_name in existing_charts:
            existing_charts.setdefault(new_name, existing_charts[previous_name])

    chart_ids: dict[str, int] = {}
    for spec in chart_specs(datasets):
        chart_ids[spec["name"]] = ensure_chart(
            api,
            spec["name"],
            spec["dataset"],
            spec["viz"],
            spec["params"],
            existing_charts,
        )
    print(f"charts: {len(chart_ids)}")

    rows = layout_rows(chart_ids)
    position = build_position(rows, chart_ids)

    category_charts = [
        "Бюджет по сегментам",
        "Бюджет по категориям",
        FILTERED_BUDGET_CHART,
        "Выбранные предложения",
        BANK_REVENUE_CHART,
        CASHBACK_PAYOUT_CHART,
        FILTERED_PROFIT_CHART,
        *(name for name, _ in TURNOVER_METRICS),
        *(name for name, _ in BANK_REVENUE_BREAKDOWNS),
    ]
    for _, bar_name, donut_name in PROFIT_BREAKDOWNS:
        category_charts.extend((bar_name, donut_name))
    segment_charts = [*category_charts, "Портреты сегментов", MONTHLY_FINANCES_CHART]
    all_chart_ids = list(chart_ids.values())
    metadata = {
        "native_filter_configuration": native_filters(
            datasets["segment_profiles"],
            datasets["selected_offers"],
            all_chart_ids,
            [chart_ids[name] for name in segment_charts],
            [chart_ids[name] for name in category_charts],
        ),
        "chart_configuration": {},
        "color_scheme": "supersetColors",
        "label_colors": {
            MONTHLY_SPEND_LABEL: "#e05a65",
            MONTHLY_INCOME_LABEL: "#36b781",
            PROFIT_LABEL: "#36b781",
        },
        "shared_label_colors": {},
        "cross_filters_enabled": False,
        "default_filters": "{}",
        "expanded_slices": {},
        "filter_scopes": {},
        "refresh_frequency": 0,
        "timed_refresh_immune_slices": [],
    }
    dashboard_id = ensure_dashboard(api, position, metadata)
    print(f"dashboard: {DASHBOARD_TITLE} (id={dashboard_id})")
    print(f"URL: {BASE_URL}/superset/dashboard/{DASHBOARD_SLUG}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
