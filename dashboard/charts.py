"""Chart specifications for the cashback dashboard."""

from __future__ import annotations

import json
from typing import Any

from dashboard.config import (
    BANK_REVENUE_BREAKDOWNS,
    BANK_REVENUE_CHART,
    BUDGET_COST_LABEL,
    BUDGET_LIMIT_CHART,
    BUDGET_USED_CHART,
    CASHBACK_PAYOUT_CHART,
    FILTERED_BUDGET_CHART,
    FILTERED_PROFIT_CHART,
    MONEY,
    MONEY_AXIS,
    MONTHLY_FINANCES_CHART,
    MONTHLY_INCOME_LABEL,
    MONTHLY_SPEND_LABEL,
    PCT_100,
    PROFIT_BREAKDOWNS,
    PROFIT_LABEL,
    TOTAL_PROFIT_CHART,
    TURNOVER_METRICS,
)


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
        "header_font_size": 0.38,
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
        "show_legend": False,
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


def donut_chart(
    dataset_id: int, dimension: str, metric: dict[str, Any],
) -> dict[str, Any]:
    return {
        "datasource": f"{dataset_id}__table",
        "groupby": [dimension],
        "metric": metric,
        "sort_by_metric": True,
        "number_format": MONEY,
        "donut": True,
        "innerRadius": 42,
        "outerRadius": 85,
        "show_labels": True,
        "label_type": "percent",
        "show_labels_threshold": 6,
        "labels_outside": False,
        "show_legend": True,
        "legendOrientation": "right",
        "legendType": "scroll",
        "legendMargin": 279,
        "color_scheme": "supersetColors",
        "adhoc_filters": [],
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


def chart_specs(ds: dict[str, int]) -> list[dict[str, Any]]:
    summary = ds["summary_metrics"]
    profiles = ds["segment_profiles"]
    offers = ds["selected_offers"]
    economics = ds["selected_offer_economics"]
    budget = adhoc("budget_cost", "SUM", BUDGET_COST_LABEL)
    expected_revenue = adhoc("expected_revenue", "SUM", "Доход банка, руб.")
    profit = adhoc("expected_profit", "SUM", PROFIT_LABEL)
    specs: list[dict[str, Any]] = []

    def add(name: str, dataset: int, viz: str, params: dict[str, Any]) -> None:
        specs.append({"name": name, "dataset": dataset, "viz": viz, "params": params})

    for name, column, subheader, number_format in [
        (BUDGET_LIMIT_CHART, "budget_limit", "руб.", MONEY),
        (BUDGET_USED_CHART, "budget_used", "руб. · покупки 2024 года", MONEY),
        ("Использование бюджета", "budget_used_pct", "% от лимита", PCT_100),
    ]:
        add(
            name, summary, "big_number_total",
            big_number(summary, adhoc(column, "MAX", name), subheader, number_format),
        )

    for name, dimension in [
        ("Бюджет по сегментам", "segment_name"),
        ("Бюджет по категориям", "category_name"),
    ]:
        add(
            name, offers, "echarts_timeseries_bar",
            horizontal_bar(offers, dimension, budget, BUDGET_COST_LABEL, ".3~s"),
        )

    for name, column in TURNOVER_METRICS:
        add(
            name, economics, "big_number_total",
            big_number(economics, adhoc(column, "SUM", name), "руб.", MONEY),
        )

    add(
        BANK_REVENUE_CHART, economics, "big_number_total",
        big_number(economics, expected_revenue, "руб. · маржа с прироста оборота", MONEY),
    )
    add(
        CASHBACK_PAYOUT_CHART, economics, "big_number_total",
        big_number(
            economics, adhoc("cashback_cost", "SUM", CASHBACK_PAYOUT_CHART), "руб. · прогноз", MONEY,
        ),
    )
    for name, dimension in BANK_REVENUE_BREAKDOWNS:
        add(name, economics, "pie", donut_chart(economics, dimension, expected_revenue))

    add(
        TOTAL_PROFIT_CHART, offers, "big_number_total",
        big_number(offers, profit, "руб. · все предложения", MONEY),
    )
    add(
        FILTERED_PROFIT_CHART, offers, "big_number_total",
        big_number(offers, profit, "руб. · доход минус выплаты", MONEY),
    )
    for dimension, bar_name, donut_name in PROFIT_BREAKDOWNS:
        add(
            bar_name, offers, "echarts_timeseries_bar",
            horizontal_bar(offers, dimension, profit, PROFIT_LABEL, ".3~s"),
        )
        add(
            donut_name, offers, "pie",
            donut_chart(offers, dimension, profit) | {
                "adhoc_filters": [{
                    "clause": "HAVING",
                    "expressionType": "SQL",
                    "filterOptionName": "filter_positive_profit",
                    "sqlExpression": "SUM(expected_profit) > 0",
                }],
            },
        )

    add(
        FILTERED_BUDGET_CHART, offers, "big_number_total",
        big_number(offers, budget, "руб. · по фильтрам", MONEY),
    )
    add(
        "Выбранные предложения", offers, "table",
        raw_table(
            offers,
            ["segment_name", "category_name", "rate_pct", "users_count", "budget_cost"],
            [["segment_name", True], ["budget_cost", False]],
        ),
    )
    add(
        "Портреты сегментов", profiles, "table",
        raw_table(
            profiles,
            [
                "segment_name", "users_count", "avg_monthly_spend", "avg_transaction_count",
                "avg_check", "favorite_categories", "previous_cashback_response",
            ],
            [["segment_name", True]],
        ),
    )
    add(
        MONTHLY_FINANCES_CHART, profiles, "echarts_timeseries_bar",
        grouped_bar(
            profiles,
            "segment_name",
            [
                adhoc("avg_monthly_spend", "MAX", MONTHLY_SPEND_LABEL),
                {
                    "expressionType": "SQL",
                    "sqlExpression": "MAX(avg_income) / 12.0",
                    "label": MONTHLY_INCOME_LABEL,
                    "hasCustomLabel": True,
                    "optionName": "metric_monthly_income",
                },
            ],
        ) | {
            "stack": None,
            "x_axis_label_rotation": 35,
            "y_axis_title": "₽ в месяц",
            "y_axis_title_position": "Top",
        },
    )
    return specs
