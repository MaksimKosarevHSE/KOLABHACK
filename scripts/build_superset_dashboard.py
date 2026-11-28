#!/usr/bin/env python3
"""Создаёт дашборд «Персональный кешбэк» в Apache Superset.

Скрипт идемпотентный: datasets, метрики, графики и дашборд создаются,
если их ещё нет, и обновляются, если уже существуют. Источник данных —
таблицы схемы ``dashboard`` в PostgreSQL (см. scripts/load_dashboard_data.py).

Запуск:
    python3 scripts/build_superset_dashboard.py

Переменные окружения:
    SUPERSET_URL   по умолчанию http://localhost:8088
    SUPERSET_USER  по умолчанию admin
    SUPERSET_PASS  по умолчанию admin
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import requests

BASE_URL = os.environ.get("SUPERSET_URL", "http://localhost:8088").rstrip("/")
USERNAME = os.environ.get("SUPERSET_USER", "admin")
PASSWORD = os.environ.get("SUPERSET_PASS", "admin")

DATABASE_NAME = "Cashback"
SCHEMA = "dashboard"
DASHBOARD_TITLE = "Персональный кешбэк"
DASHBOARD_SLUG = "personal-cashback"

DATASET_TABLES = [
    "summary_metrics",
    "segment_profiles",
    "selected_offers",
    "uplift_predictions",
    "customer_segments",
]
VIRTUAL_DATASET = "uplift_predictions_dashboard"
VIRTUAL_SQL = """
SELECT
    predictions.*,
    profiles.segment_name
FROM dashboard.uplift_predictions AS predictions
JOIN dashboard.segment_profiles AS profiles
    USING (segment_id)
""".strip()

COLUMN_LABELS: dict[str, dict[str, str]] = {
    "summary_metrics": {
        "snapshot_id": "Снимок",
        "users_total": "Клиентов",
        "users_with_offers": "Клиентов с предложениями",
        "segments_count": "Сегментов",
        "budget_limit": "Доступный бюджет, руб.",
        "budget_used": "Использованный бюджет, руб.",
        "budget_used_pct": "Использование бюджета, %",
        "expected_uplift_rub": "Ожидаемый прирост оборота, руб.",
        "expected_profit": "Ожидаемый эффект, руб.",
    },
    "segment_profiles": {
        "segment_id": "ID сегмента",
        "segment_name": "Сегмент",
        "users_count": "Клиентов",
        "avg_age": "Средний возраст",
        "avg_income": "Средний годовой доход, руб.",
        "avg_monthly_spend": "Расходы в месяц, руб.",
        "avg_transaction_count": "Транзакций",
        "avg_check": "Средний чек, руб.",
        "favorite_categories": "Любимые категории",
        "online_share": "Доля онлайн-покупок",
        "previous_cashback_response": "Реакция на кешбэк",
    },
    "selected_offers": {
        "segment_id": "ID сегмента",
        "segment_name": "Сегмент",
        "category_id": "ID категории",
        "category_name": "Категория",
        "rate_pct": "Ставка, %",
        "users_count": "Клиентов",
        "baseline_spend": "Базовый оборот, руб.",
        "expected_uplift_rub": "Ожидаемый прирост, руб.",
        "expected_uplift_pct": "Ожидаемый прирост, %",
        "budget_cost": "Стоимость кешбэка, руб.",
        "expected_profit": "Ожидаемый эффект, руб.",
    },
    "uplift_predictions": {
        "segment_id": "ID сегмента",
        "category_id": "ID категории",
        "category_name": "Категория",
        "rate_pct": "Ставка, %",
        "users_count": "Клиентов",
        "baseline_spend": "Базовый оборот, руб.",
        "expected_spend": "Ожидаемый оборот, руб.",
        "uplift_rub": "Прирост оборота, руб.",
        "uplift_pct": "Прирост оборота, %",
        "cashback_cost": "Стоимость кешбэка, руб.",
        "category_margin": "Маржинальность категории",
        "expected_revenue": "Ожидаемый доход, руб.",
        "expected_profit": "Ожидаемый эффект, руб.",
        "confidence": "Уверенность прогноза",
    },
    "customer_segments": {
        "user_id": "ID клиента",
        "segment_id": "ID сегмента",
        "segment_name": "Сегмент",
        "monthly_spend": "Траты в месяц, руб.",
        "transaction_count": "Транзакций",
        "average_check": "Средний чек, руб.",
        "income_rub_year": "Годовой доход, руб.",
        "top_category_id": "Основная категория",
        "online_share": "Доля онлайн-покупок",
        "refund_share": "Доля возвратов",
        "cashback_response": "Реакция на кешбэк",
    },
}

MONEY = ",.2f"
MONEY_AXIS = ",.0f"
COUNT = ",.0f"
PCT_100 = ",.2f"
PCT_01 = ".1%"

METRICS: dict[str, list[dict[str, Any]]] = {
    "selected_offers": [
        ("Использованный бюджет", "SUM(budget_cost)", MONEY),
        ("Базовый оборот", "SUM(baseline_spend)", MONEY),
        ("Ожидаемый прирост", "SUM(expected_uplift_rub)", MONEY),
        (
            "Оборот с предложением",
            "SUM(baseline_spend + expected_uplift_rub)",
            MONEY,
        ),
        ("Ожидаемый эффект", "SUM(expected_profit)", MONEY),
        ("Количество предложений", "COUNT(*)", COUNT),
        ("Средняя ставка", "AVG(rate_pct)", PCT_100),
    ],
    VIRTUAL_DATASET: [
        ("Стоимость вариантов", "SUM(cashback_cost)", MONEY),
        ("Uplift вариантов", "SUM(uplift_rub)", MONEY),
        ("Эффект вариантов", "SUM(expected_profit)", MONEY),
    ],
}


class Superset:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.token = ""
        self._login()

    def _login(self) -> None:
        response = self.session.post(
            f"{BASE_URL}/api/v1/security/login",
            json={
                "username": USERNAME,
                "password": PASSWORD,
                "provider": "db",
                "refresh": True,
            },
            timeout=30,
        )
        response.raise_for_status()
        self.token = response.json()["access_token"]
        self.session.headers.update(
            {"Authorization": f"Bearer {self.token}"}
        )
        csrf = self.session.get(
            f"{BASE_URL}/api/v1/security/csrf_token/", timeout=30
        )
        if csrf.ok:
            self.session.headers.update(
                {"X-CSRFToken": csrf.json().get("result", "")}
            )

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.session.request(
            method, f"{BASE_URL}{path}", timeout=120, **kwargs
        )
        if not response.ok:
            raise RuntimeError(
                f"{method} {path} -> {response.status_code}: {response.text[:800]}"
            )
        return response.json() if response.content else {}

    def list(self, path: str, page_size: int = 200) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        page = 0
        while True:
            payload = self.request(
                "GET",
                path,
                params={
                    "q": f"(page:{page},page_size:{page_size})",
                },
            )
            batch = payload.get("result", [])
            result.extend(batch)
            if len(result) >= payload.get("count", 0) or not batch:
                return result
            page += 1


def adhoc(column: str, aggregate: str, label: str) -> dict[str, Any]:
    return {
        "expressionType": "SIMPLE",
        "column": {"column_name": column},
        "aggregate": aggregate,
        "label": label,
        "hasCustomLabel": True,
        "optionName": f"metric_{aggregate.lower()}_{column}",
        "sqlExpression": None,
    }


def ensure_database(api: Superset) -> int:
    for database in api.list("/api/v1/database/"):
        if database["database_name"] == DATABASE_NAME:
            return int(database["id"])
    payload = api.request(
        "POST",
        "/api/v1/database/",
        json={
            "database_name": DATABASE_NAME,
            "sqlalchemy_uri": (
                "postgresql+psycopg2://cashback:cashback@postgres:5432/cashback"
            ),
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


def big_number(
    dataset_id: int,
    metric: dict[str, Any],
    subheader: str,
    number_format: str,
) -> dict[str, Any]:
    return {
        "datasource": f"{dataset_id}__table",
        "metric": metric,
        "subheader": subheader,
        "y_axis_format": number_format,
        "header_font_size": 0.45,
        "subheader_font_size": 0.15,
        "time_format": "smart_date",
        "adhoc_filters": [],
    }


def horizontal_bar(
    dataset_id: int,
    dimension: str,
    metric: Any,
    sort_by: str,
    number_format: str = MONEY_AXIS,
) -> dict[str, Any]:
    return {
        "datasource": f"{dataset_id}__table",
        "x_axis": dimension,
        "metrics": [metric],
        "groupby": [],
        "orientation": "horizontal",
        "show_value": True,
        "y_axis_format": number_format,
        "x_axis_sort": sort_by,
        "x_axis_sort_asc": False,
        "row_limit": 100,
        "adhoc_filters": [],
        "rich_tooltip": True,
        "order_desc": True,
        "color_scheme": "supersetColors",
    }


def grouped_bar(
    dataset_id: int,
    dimension: str,
    metrics: list[Any],
    number_format: str = MONEY_AXIS,
) -> dict[str, Any]:
    return {
        "datasource": f"{dataset_id}__table",
        "x_axis": dimension,
        "metrics": metrics,
        "groupby": [],
        "orientation": "vertical",
        "show_value": False,
        "y_axis_format": number_format,
        "row_limit": 100,
        "adhoc_filters": [],
        "rich_tooltip": True,
        "show_legend": True,
        "legendOrientation": "top",
        "color_scheme": "supersetColors",
    }


def raw_table(
    dataset_id: int,
    columns: list[str],
    order_by: list[list[Any]] | None = None,
    row_limit: int = 100,
) -> dict[str, Any]:
    return {
        "datasource": f"{dataset_id}__table",
        "query_mode": "raw",
        "all_columns": columns,
        "order_by_cols": [
            json.dumps(item, ensure_ascii=False) for item in (order_by or [])
        ],
        "row_limit": row_limit,
        "include_search": True,
        "server_pagination": False,
        "show_cell_bars": False,
        "color_pn": False,
        "align_pn": False,
        "adhoc_filters": [],
    }


def bubble(
    dataset_id: int,
    x: dict[str, Any],
    y: dict[str, Any],
    size: dict[str, Any],
    entity: str,
    series: str | None,
    x_format: str = MONEY,
    y_format: str = MONEY,
    size_format: str = MONEY,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "datasource": f"{dataset_id}__table",
        "x": x,
        "y": y,
        "size": size,
        "entity": entity,
        "xAxisFormat": x_format,
        "y_axis_format": y_format,
        "tooltipSizeFormat": size_format,
        "max_bubble_size": "40",
        "adhoc_filters": [],
        "row_limit": 500,
        "color_scheme": "supersetColors",
        "show_legend": True,
        "legendOrientation": "top",
        "opacity": 0.7,
    }
    if series:
        params["series"] = series
    return params


def line_chart(
    dataset_id: int,
    metrics: list[Any],
    series: str | None,
    y_format: str = MONEY,
) -> dict[str, Any]:
    return {
        "datasource": f"{dataset_id}__table",
        "x_axis": "rate_pct",
        "metrics": metrics,
        "groupby": [series] if series else [],
        "row_limit": 1000,
        "y_axis_format": y_format,
        "x_axis_sort": "rate_pct",
        "x_axis_sort_asc": True,
        "show_legend": True,
        "legendOrientation": "top",
        "rich_tooltip": True,
        "adhoc_filters": [],
        "color_scheme": "supersetColors",
        "x_axis_title": "Ставка кешбэка, %",
    }


def chart_specs(ds: dict[str, int]) -> list[dict[str, Any]]:
    summary = ds["summary_metrics"]
    profiles = ds["segment_profiles"]
    offers = ds["selected_offers"]
    uplift = ds[VIRTUAL_DATASET]

    specs: list[dict[str, Any]] = []

    def add(name: str, dataset: int, viz: str, params: dict[str, Any]) -> None:
        specs.append(
            {"name": name, "dataset": dataset, "viz": viz, "params": params}
        )

    # --- 6.2 Итог решения -------------------------------------------------
    for name, column, subheader, fmt in [
        ("Клиентов", "users_total", "всего клиентов", COUNT),
        (
            "Клиентов с предложениями",
            "users_with_offers",
            "получат кешбэк",
            COUNT,
        ),
        ("Сегментов", "segments_count", "в решении", COUNT),
        ("Доступный бюджет", "budget_limit", "руб.", MONEY),
        ("Использованный бюджет", "budget_used", "руб.", MONEY),
        ("Использование бюджета", "budget_used_pct", "% от лимита", PCT_100),
        (
            "Ожидаемый прирост оборота",
            "expected_uplift_rub",
            "руб.",
            MONEY,
        ),
        ("Ожидаемый эффект", "expected_profit", "руб.", MONEY),
    ]:
        add(
            name,
            summary,
            "big_number_total",
            big_number(summary, adhoc(column, "MAX", name), subheader, fmt),
        )

    add(
        "Использование бюджета, %",
        summary,
        "gauge_chart",
        {
            "datasource": f"{summary}__table",
            "metric": adhoc("budget_used_pct", "MAX", "Использование бюджета"),
            "min_val": 0,
            "max_val": 100,
            "number_format": PCT_100,
            "show_progress": True,
            "show_pointer": True,
            "show_axis_tick": True,
            "split_number": 4,
            "start_angle": 225,
            "end_angle": -45,
            "overlap": True,
            "round_cap": False,
            "animation": True,
            "font_size": 15,
            "value_formatter": "{value}%",
            "adhoc_filters": [],
        },
    )

    # --- 6.3 Распределение бюджета ---------------------------------------
    add(
        "Бюджет по сегментам",
        offers,
        "echarts_timeseries_bar",
        horizontal_bar(
            offers, "segment_name", "Использованный бюджет", "Использованный бюджет"
        ),
    )
    add(
        "Бюджет по категориям",
        offers,
        "echarts_timeseries_bar",
        horizontal_bar(
            offers, "category_name", "Использованный бюджет", "Использованный бюджет"
        ),
    )
    add(
        "Ставки в выбранных предложениях",
        offers,
        "echarts_timeseries_bar",
        {
            "datasource": f"{offers}__table",
            "x_axis": "rate_pct",
            "metrics": [adhoc("rate_pct", "COUNT", "Предложений")],
            "groupby": [],
            "orientation": "vertical",
            "show_value": True,
            "y_axis_format": COUNT,
            "x_axis_sort": "rate_pct",
            "x_axis_sort_asc": True,
            "row_limit": 100,
            "adhoc_filters": [],
            "rich_tooltip": True,
            "color_scheme": "supersetColors",
            "x_axis_title": "Ставка кешбэка, %",
        },
    )

    # --- 6.4 Сегменты клиентов -------------------------------------------
    add(
        "Портреты сегментов",
        profiles,
        "table",
        raw_table(
            profiles,
            [
                "segment_name",
                "users_count",
                "avg_age",
                "avg_income",
                "avg_monthly_spend",
                "avg_transaction_count",
                "avg_check",
                "favorite_categories",
                "online_share",
                "previous_cashback_response",
            ],
            [["segment_name", True]],
        ),
    )
    add(
        "Размер сегментов",
        profiles,
        "echarts_timeseries_bar",
        horizontal_bar(
            profiles,
            "segment_name",
            adhoc("users_count", "MAX", "Клиентов"),
            "Клиентов",
            COUNT,
        ),
    )
    add(
        "Расходы и средний чек",
        profiles,
        "echarts_timeseries_bar",
        grouped_bar(
            profiles,
            "segment_name",
            [
                adhoc("avg_monthly_spend", "MAX", "Расходы в месяц"),
                adhoc("avg_check", "MAX", "Средний чек"),
            ],
        ),
    )
    add(
        "Онлайн-покупки и реакция на кешбэк",
        profiles,
        "bubble_v2",
        bubble(
            profiles,
            adhoc("online_share", "MAX", "Доля онлайн-покупок"),
            adhoc("previous_cashback_response", "MAX", "Реакция на кешбэк"),
            adhoc("users_count", "MAX", "Клиентов"),
            "segment_name",
            None,
            x_format=PCT_01,
            y_format=PCT_01,
            size_format=COUNT,
        ),
    )

    # --- 6.5 Выбранные предложения ---------------------------------------
    for name, metric, subheader, fmt in [
        ("Предложений в выборке", "Количество предложений", "шт.", COUNT),
        ("Бюджет выборки", "Использованный бюджет", "руб.", MONEY),
        ("Uplift выборки", "Ожидаемый прирост", "руб.", MONEY),
        ("Эффект выборки", "Ожидаемый эффект", "руб.", MONEY),
        ("Средняя ставка", "Средняя ставка", "%", PCT_100),
    ]:
        add(
            name,
            offers,
            "big_number_total",
            big_number(offers, metric, subheader, fmt),
        )

    add(
        "Выбранные предложения",
        offers,
        "table",
        raw_table(
            offers,
            [
                "segment_name",
                "category_name",
                "rate_pct",
                "users_count",
                "baseline_spend",
                "expected_uplift_rub",
                "expected_uplift_pct",
                "budget_cost",
                "expected_profit",
            ],
            [["segment_name", True], ["expected_profit", False]],
        ),
    )
    add(
        "Стоимость и эффект предложений",
        offers,
        "bubble_v2",
        bubble(
            offers,
            adhoc("budget_cost", "SUM", "Стоимость кешбэка"),
            adhoc("expected_profit", "SUM", "Ожидаемый эффект"),
            adhoc("expected_uplift_rub", "SUM", "Ожидаемый прирост"),
            "category_name",
            "segment_name",
        ),
    )
    add(
        "Оборот до и после предложения",
        offers,
        "echarts_timeseries_bar",
        grouped_bar(
            offers,
            "category_name",
            ["Базовый оборот", "Оборот с предложением"],
        ),
    )

    # --- 6.6 Обоснование ставки ------------------------------------------
    add(
        "Эффект в зависимости от ставки",
        uplift,
        "echarts_timeseries_line",
        line_chart(uplift, ["Эффект вариантов"], "category_name"),
    )
    add(
        "Uplift и стоимость кешбэка",
        uplift,
        "echarts_timeseries_line",
        line_chart(
            uplift, ["Uplift вариантов", "Стоимость вариантов"], None
        ),
    )
    add(
        "Альтернативные варианты",
        uplift,
        "table",
        raw_table(
            uplift,
            [
                "segment_name",
                "category_name",
                "rate_pct",
                "baseline_spend",
                "expected_spend",
                "uplift_rub",
                "uplift_pct",
                "cashback_cost",
                "category_margin",
                "expected_revenue",
                "expected_profit",
                "confidence",
            ],
            [["segment_name", True], ["category_name", True], ["rate_pct", True]],
            row_limit=500,
        ),
    )
    return specs


# ---------------------------------------------------------------------------
# Dashboard layout
# ---------------------------------------------------------------------------

INTRO = (
    "### Персональный кешбэк\n"
    "Подбор категорий и ставок кешбэка для клиентских сегментов "
    "на октябрь — декабрь 2025 года.\n\n"
    "**DEMO:** сегментация и прогнозные показатели являются синтетическими."
)

SECTION_BUDGET = "## Распределение бюджета"
SECTION_SEGMENTS = "## Сегменты клиентов"
SECTION_OFFERS = "## Выбранные предложения"
SECTION_RATES = "## Обоснование ставки"


def layout_rows(chart_ids: dict[str, int]) -> list[list[dict[str, Any]]]:
    """Возвращает строки дашборда: списки элементов с шириной."""
    c = chart_ids

    def chart(name: str, width: int, height: int = 50) -> dict[str, Any]:
        return {"kind": "chart", "name": name, "width": width, "height": height}

    def md(code: str, height: int = 16) -> dict[str, Any]:
        return {"kind": "markdown", "code": code, "width": 12, "height": height}

    rows: list[list[dict[str, Any]]] = [
        [md(INTRO, 22)],
        [
            chart("Клиентов", 3, 26),
            chart("Клиентов с предложениями", 3, 26),
            chart("Сегментов", 3, 26),
            chart("Доступный бюджет", 3, 26),
        ],
        [
            chart("Использованный бюджет", 3, 26),
            chart("Использование бюджета", 3, 26),
            chart("Ожидаемый прирост оборота", 3, 26),
            chart("Ожидаемый эффект", 3, 26),
        ],
        [chart("Использование бюджета, %", 6, 30)],
        [md(SECTION_BUDGET)],
        [
            chart("Бюджет по сегментам", 6),
            chart("Бюджет по категориям", 6),
        ],
        [chart("Ставки в выбранных предложениях", 12)],
        [md(SECTION_SEGMENTS)],
        [chart("Портреты сегментов", 12, 60)],
        [
            chart("Размер сегментов", 6),
            chart("Расходы и средний чек", 6),
        ],
        [chart("Онлайн-покупки и реакция на кешбэк", 12)],
        [md(SECTION_OFFERS)],
        [
            chart("Предложений в выборке", 2, 26),
            chart("Бюджет выборки", 3, 26),
            chart("Uplift выборки", 3, 26),
            chart("Эффект выборки", 2, 26),
            chart("Средняя ставка", 2, 26),
        ],
        [chart("Выбранные предложения", 12, 60)],
        [
            chart("Стоимость и эффект предложений", 6),
            chart("Оборот до и после предложения", 6),
        ],
        [md(SECTION_RATES)],
        [
            chart("Эффект в зависимости от ставки", 6),
            chart("Uplift и стоимость кешбэка", 6),
        ],
        [chart("Альтернативные варианты", 12, 70)],
    ]
    # Элемент без имени чарта в c — ошибка конфигурации.
    for row in rows:
        for item in row:
            if item["kind"] == "chart":
                assert item["name"] in c, item["name"]
    return rows


def build_position(rows: list[list[dict[str, Any]]], chart_ids: dict[str, int]) -> dict[str, Any]:
    position: dict[str, Any] = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {
            "type": "ROOT",
            "id": "ROOT_ID",
            "children": ["GRID_ID"],
            "parents": [],
        },
        "GRID_ID": {
            "type": "GRID",
            "id": "GRID_ID",
            "children": [],
            "parents": ["ROOT_ID"],
        },
        "HEADER_ID": {
            "type": "HEADER",
            "id": "HEADER_ID",
            "meta": {"text": DASHBOARD_TITLE},
        },
    }

    for row_index, row in enumerate(rows):
        row_id = f"ROW-{row_index}"
        position[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": [],
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
        position["GRID_ID"]["children"].append(row_id)

        for item_index, item in enumerate(row):
            column_id = f"COLUMN-{row_index}-{item_index}"
            position[column_id] = {
                "type": "COLUMN",
                "id": column_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", row_id],
                "meta": {
                    "width": item["width"],
                    "background": "BACKGROUND_TRANSPARENT",
                },
            }
            position[row_id]["children"].append(column_id)

            if item["kind"] == "markdown":
                key = f"MARKDOWN-{row_index}-{item_index}"
                position[key] = {
                    "type": "MARKDOWN",
                    "id": key,
                    "children": [],
                    "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                    "meta": {
                        "code": item["code"],
                        "width": item["width"],
                        "height": item["height"],
                    },
                }
            else:
                name = item["name"]
                key = f"CHART-{row_index}-{item_index}"
                position[key] = {
                    "type": "CHART",
                    "id": key,
                    "children": [],
                    "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                    "meta": {
                        "chartId": chart_ids[name],
                        "width": item["width"],
                        "height": item["height"],
                        "sliceName": name,
                    },
                }
            position[column_id]["children"].append(key)
    return position


def native_filters(
    chart_ids: dict[str, int],
    offers_dataset: int,
    all_chart_ids: list[int],
    segment_scope: list[int],
    category_scope: list[int],
) -> list[dict[str, Any]]:
    def build(
        filter_id: str,
        name: str,
        column: str,
        scope: list[int],
    ) -> dict[str, Any]:
        excluded = [cid for cid in all_chart_ids if cid not in scope]
        return {
            "id": filter_id,
            "name": name,
            "filterType": "filter_select",
            "targets": [
                {"datasetId": offers_dataset, "column": {"name": column}}
            ],
            "defaultDataMask": {
                "extraFormData": {},
                "filterState": {},
                "ownState": {},
            },
            "controlValues": {
                "multiSelect": True,
                "enableEmptyFilter": False,
                "inverseSelection": False,
                "searchAllOptions": True,
                "defaultToFirstItem": False,
            },
            "scope": {"rootPath": ["ROOT_ID"], "excluded": excluded},
            "chartsInScope": scope,
            "tabsInScope": [],
            "cascadeParentIds": [],
            "type": "NATIVE_FILTER",
            "description": "",
        }

    return [
        build("NATIVE_FILTER-segment", "Сегмент", "segment_name", segment_scope),
        build(
            "NATIVE_FILTER-category", "Категория", "category_name", category_scope
        ),
    ]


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
        # ``positions`` внутри json_metadata заставляет Superset пересобрать
        # связь dashboard_slices. Без него графики создаются, но дашборд
        # показывает «no chart definition associated with this component».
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
