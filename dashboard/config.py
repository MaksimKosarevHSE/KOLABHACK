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

METRICS: dict[str, list[tuple[str, str, str]]] = {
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
