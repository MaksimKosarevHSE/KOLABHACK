"""Границы периодов кейса из data/offer_rules.json.

    2024-01..2024-12  история (по ней считается бюджет и baseline);
    2025-01..2025-09  кампании (offers_log);
    2025-10..2025-12  горизонт оценки: данных нет, кэшбэк считаем сами.

Горизонт оценки не должен попадать ни в сплиты, ни в train, ни в оценку эффекта.
"""

from __future__ import annotations

import polars as pl

HISTORY_START = "2024-01"
HISTORY_END = "2024-12"
CAMPAIGN_START = "2025-01"
CAMPAIGN_END = "2025-09"
EVAL_START = "2025-10"
EVAL_END = "2025-12"


def evaluation_mask(month_col: str = "month") -> pl.Expr:
    """True для месяцев горизонта оценки."""
    return pl.col(month_col).is_between(pl.lit(EVAL_START), pl.lit(EVAL_END))


def drop_evaluation(lf: pl.LazyFrame, month_col: str = "month") -> pl.LazyFrame:
    """Убирает строки горизонта оценки (2025-10..2025-12)."""
    return lf.filter(~evaluation_mask(month_col))
