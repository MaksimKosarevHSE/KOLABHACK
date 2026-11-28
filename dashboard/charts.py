"""Chart specifications for the cashback dashboard."""

from __future__ import annotations

import json
from typing import Any

from dashboard.config import COUNT, MONEY, MONEY_AXIS, PCT_01, PCT_100, VIRTUAL_DATASET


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
