"""Superset connection and dashboard configuration."""

from __future__ import annotations

import os

BASE_URL = os.environ.get("SUPERSET_URL", "http://localhost:8088").rstrip("/")
USERNAME = os.environ.get("SUPERSET_USER", "admin")
PASSWORD = os.environ.get("SUPERSET_PASS", "admin")

DATABASE_NAME = "Cashback"
DASHBOARD_DATABASE_URI = os.environ.get(
    "SUPERSET_DASHBOARD_DATABASE_URI",
    "postgresql+psycopg2://cashback:cashback@postgres:5432/cashback",
)
SCHEMA = "dashboard"
DASHBOARD_TITLE = "Персональный кешбэк"
DASHBOARD_SLUG = "personal-cashback"

DATASET_TABLES = (
    "summary_metrics",
    "segment_profiles",
    "selected_offers",
    "selected_offer_economics",
)

COLUMN_LABELS: dict[str, dict[str, str]] = {
    "summary_metrics": {
        "snapshot_id": "Снимок",
        "users_total": "Клиентов",
        "users_with_offers": "Клиентов с предложениями",
        "segments_count": "Сегментов",
        "budget_limit": "Доступный бюджет, руб.",
        "budget_used": "Номинальный расход, руб.",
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
        "budget_cost": "Номинальный расход, руб.",
        "expected_profit": "Ожидаемый эффект, руб.",
    },
    "selected_offer_economics": {
        "segment_name": "Сегмент",
        "category_name": "Категория",
        "baseline_spend": "Оборот без предложений, руб.",
        "expected_spend": "Оборот с предложениями, руб.",
        "uplift_rub": "Прирост оборота, руб.",
        "expected_revenue": "Доход банка, руб.",
        "cashback_cost": "Прогноз выплат кешбэка, руб.",
    },
}

MONEY = ",.2f"
MONEY_AXIS = ",.0f"
PCT_100 = ",.2f"

MONTHLY_FINANCES_CHART = "Расходы и доходы в месяц"
MONTHLY_SPEND_LABEL = "Расходы"
MONTHLY_INCOME_LABEL = "Доходы"

BUDGET_LIMIT_CHART = "Лимит бюджета"
BUDGET_USED_CHART = "Номинальный расход"
FILTERED_BUDGET_CHART = "Номинал по фильтрам"
BUDGET_COST_LABEL = "Номинальный расход, руб."

TURNOVER_METRICS = (
    ("Оборот без предложений", "baseline_spend"),
    ("Оборот с предложениями", "expected_spend"),
    ("Прирост оборота", "uplift_rub"),
)
BANK_REVENUE_CHART = "Доход банка"
CASHBACK_PAYOUT_CHART = "Выплаты кешбэка"
BANK_REVENUE_BREAKDOWNS = (
    ("Доход банка по категориям", "category_name"),
    ("Доход банка по сегментам", "segment_name"),
)

PROFIT_LABEL = "Прибыль, руб."
TOTAL_PROFIT_CHART = "Прибыль за квартал"
FILTERED_PROFIT_CHART = "Прибыль выборки"
PROFIT_BREAKDOWNS = (
    ("segment_name", "Прибыль по сегментам", "Доли прибыльных сегментов"),
    ("category_name", "Прибыль по категориям", "Доли прибыльных категорий"),
)
