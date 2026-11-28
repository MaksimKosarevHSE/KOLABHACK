"""Dashboard layout and interactive filters."""

from __future__ import annotations

from typing import Any

from dashboard.config import (
    BANK_REVENUE_BREAKDOWNS,
    BANK_REVENUE_CHART,
    BUDGET_LIMIT_CHART,
    BUDGET_USED_CHART,
    CASHBACK_PAYOUT_CHART,
    DASHBOARD_TITLE,
    FILTERED_BUDGET_CHART,
    FILTERED_PROFIT_CHART,
    MONTHLY_FINANCES_CHART,
    PROFIT_BREAKDOWNS,
    TOTAL_PROFIT_CHART,
    TURNOVER_METRICS,
)


INTRO = "Октябрь–декабрь 2025 года."

DASHBOARD_CSS = """
.dashboard-component-header {
    position: relative;
    padding-inline-start: 14px;
    border-bottom: 1px solid color-mix(in srgb, currentColor 16%, transparent);
}
.dashboard-component-header::before {
    content: "";
    position: absolute;
    inset-inline-start: 0;
    top: 50%;
    transform: translateY(-50%);
    width: 3px;
    height: 18px;
    border-radius: 2px;
    background: #20a7bc;
}
""".strip()


SECTION_BUDGET = "Номинальный бюджет кешбэка"
SECTION_TURNOVER = "Прогноз оборота по выбранным предложениям"
SECTION_ECONOMICS = "Доход, выплаты и прибыль банка"
SECTION_PROFIT = "Ожидаемая прибыль"
SECTION_SEGMENTS = "Сегменты клиентов"
SECTION_OFFERS = "Выбранные предложения"


def layout_rows(chart_ids: dict[str, int]) -> list[list[dict[str, Any]]]:
    """Возвращает строки дашборда: списки элементов с шириной."""
    c = chart_ids

    def chart(name: str, width: int, height: int = 50) -> dict[str, Any]:
        return {"kind": "chart", "name": name, "width": width, "height": height}

    def header(text: str) -> dict[str, Any]:
        return {"kind": "header", "text": text, "width": 12}

    rows: list[list[dict[str, Any]]] = [
        [{"kind": "markdown", "code": INTRO, "width": 12, "height": 8}],
        [header(SECTION_BUDGET)],
        [
            chart(BUDGET_LIMIT_CHART, 3, 23),
            chart("Использование бюджета", 3, 23),
            chart(BUDGET_USED_CHART, 3, 23),
            chart(FILTERED_BUDGET_CHART, 3, 23),
        ],
        [chart("Бюджет по сегментам", 6), chart("Бюджет по категориям", 6)],
        [header(SECTION_TURNOVER)],
        [chart(name, 4, 23) for name, _ in TURNOVER_METRICS],
        [header(SECTION_ECONOMICS)],
        [
            chart(BANK_REVENUE_CHART, 3, 23),
            chart(CASHBACK_PAYOUT_CHART, 3, 23),
            chart(FILTERED_PROFIT_CHART, 3, 23),
            chart(TOTAL_PROFIT_CHART, 3, 23),
        ],
        [chart(name, 6, 43) for name, _ in BANK_REVENUE_BREAKDOWNS],
        [header(SECTION_PROFIT)],
        [chart(bar_name, 6) for _, bar_name, _ in PROFIT_BREAKDOWNS],
        [chart(donut_name, 6, 43) for _, _, donut_name in PROFIT_BREAKDOWNS],
        [header(SECTION_SEGMENTS)],
        [chart("Портреты сегментов", 12, 42)],
        [chart(MONTHLY_FINANCES_CHART, 12, 64)],
        [header(SECTION_OFFERS)],
        [chart("Выбранные предложения", 12, 54)],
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
            elif item["kind"] == "header":
                key = f"HEADER-{row_index}-{item_index}"
                position[key] = {
                    "type": "HEADER",
                    "id": key,
                    "children": [],
                    "parents": ["ROOT_ID", "GRID_ID", row_id, column_id],
                    "meta": {
                        "text": item["text"],
                        "headerSize": "MEDIUM_HEADER",
                        "background": "BACKGROUND_TRANSPARENT",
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
    profiles_dataset: int,
    offers_dataset: int,
    all_chart_ids: list[int],
    segment_scope: list[int],
    category_scope: list[int],
) -> list[dict[str, Any]]:
    def build(
        filter_id: str,
        name: str,
        dataset: int,
        column: str,
        scope: list[int],
    ) -> dict[str, Any]:
        excluded = [cid for cid in all_chart_ids if cid not in scope]
        return {
            "id": filter_id,
            "name": name,
            "filterType": "filter_select",
            "targets": [
                {"datasetId": dataset, "column": {"name": column}}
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
        build("NATIVE_FILTER-segment", "Сегмент", profiles_dataset, "segment_name", segment_scope),
        build(
            "NATIVE_FILTER-category", "Категория", offers_dataset, "category_name", category_scope
        ),
    ]
