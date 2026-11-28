"""Создаёт дашборд «Персональный кешбэк» в Apache Superset.

Скрипт идемпотентный: datasets, метрики, графики и дашборд создаются,
если их ещё нет, и обновляются, если уже существуют. Источник данных —
таблицы схемы ``dashboard`` в PostgreSQL (см. dashboard/load.py).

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
    BASE_URL, COLUMN_LABELS, DASHBOARD_DATABASE_URI, DASHBOARD_SLUG, DASHBOARD_TITLE,
    DATABASE_NAME, DATASET_TABLES, METRICS, SCHEMA, VIRTUAL_DATASET, VIRTUAL_SQL,
)
from dashboard.layout import build_position, layout_rows, native_filters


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
    if table == VIRTUAL_DATASET:
        body = {
            "database": database_id,
            "schema": None,
            "table_name": table,
            "sql": VIRTUAL_SQL,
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

    existing_metrics = {
        metric["metric_name"]: metric for metric in detail.get("metrics", [])
    }
    metrics = []
    for name, expression, d3format in METRICS.get(table, []):
        metric: dict[str, Any] = {
            "metric_name": name,
            "expression": expression,
            "verbose_name": name,
            "d3format": d3format,
        }
        if name in existing_metrics:
            metric["id"] = existing_metrics[name]["id"]
        metrics.append(metric)

    body: dict[str, Any] = {
        "table_name": detail["table_name"],
        "database_id": detail["database"]["id"],
        "schema": detail.get("schema"),
        "columns": columns,
        "metrics": metrics,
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
        "position_json": json.dumps(position, ensure_ascii=False),
        "json_metadata": json.dumps(
            {**metadata, "positions": position}, ensure_ascii=False
        ),
    }
    if DASHBOARD_SLUG in existing:
        dashboard_id = existing[DASHBOARD_SLUG]
        api.request("PUT", f"/api/v1/dashboard/{dashboard_id}", json=body)
        return dashboard_id
    payload = api.request("POST", "/api/v1/dashboard/", json=body)
    return int(payload["id"])


def main() -> int:
    api = Superset()
    database_id = ensure_database(api)
    print(f"database: {DATABASE_NAME} (id={database_id})")

    datasets: dict[str, int] = {}
    for table in DATASET_TABLES + [VIRTUAL_DATASET]:
        dataset_id = ensure_dataset(api, database_id, table)
        configure_dataset(api, dataset_id, table)
        datasets[table] = dataset_id
        print(f"dataset: {table} (id={dataset_id})")

    existing_charts = {
        chart["slice_name"]: int(chart["id"])
        for chart in api.list("/api/v1/chart/")
    }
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

    segment_charts = [
        "Бюджет по сегментам",
        "Бюджет по категориям",
        "Ставки в выбранных предложениях",
        "Портреты сегментов",
        "Размер сегментов",
        "Расходы и средний чек",
        "Онлайн-покупки и реакция на кешбэк",
        "Предложений в выборке",
        "Бюджет выборки",
        "Uplift выборки",
        "Эффект выборки",
        "Средняя ставка",
        "Выбранные предложения",
        "Стоимость и эффект предложений",
        "Оборот до и после предложения",
        "Эффект в зависимости от ставки",
        "Uplift и стоимость кешбэка",
        "Альтернативные варианты",
    ]
    category_charts = [
        "Бюджет по сегментам",
        "Бюджет по категориям",
        "Ставки в выбранных предложениях",
        "Предложений в выборке",
        "Бюджет выборки",
        "Uplift выборки",
        "Эффект выборки",
        "Средняя ставка",
        "Выбранные предложения",
        "Стоимость и эффект предложений",
        "Оборот до и после предложения",
        "Эффект в зависимости от ставки",
        "Uplift и стоимость кешбэка",
        "Альтернативные варианты",
    ]
    all_chart_ids = list(chart_ids.values())
    metadata = {
        "native_filter_configuration": native_filters(
            chart_ids,
            datasets["selected_offers"],
            all_chart_ids,
            [chart_ids[name] for name in segment_charts],
            [chart_ids[name] for name in category_charts],
        ),
        "chart_configuration": {},
        "color_scheme": "supersetColors",
        "label_colors": {},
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
