"""Dashboard layout and interactive filters."""

from __future__ import annotations

from typing import Any

from dashboard.config import DASHBOARD_TITLE


INTRO = (
    "### Персональный кешбэк\n"
    "Подбор категорий и ставок кешбэка для клиентских сегментов "
    "на октябрь — декабрь 2025 года.\n\n"
    "Прогнозные показатели рассчитаны на основе исторических данных."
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
