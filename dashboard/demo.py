"""Генерирует реалистичные DEMO-артефакты для разработки дашборда.

Фактические пользовательские агрегаты и бюджет считаются по данным хакатона.
Сегментация, uplift и ожидаемый эффект синтетические и не являются ML-моделью.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path

import polars as pl


DATA_DIR = Path("data")
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "runs/dashboard-demo"))
DEMO_RULES_PATH = Path(__file__).resolve().parents[1] / "configs/demo_offer_rules.json"

SEGMENT_NAMES = {
    0: "DEMO · Повседневные покупки",
    1: "DEMO · Автомобилисты",
    2: "DEMO · Цифровые и мобильные",
    3: "DEMO · Семья и дом",
    4: "DEMO · Досуг и стиль жизни",
    5: "DEMO · Премиальные путешественники",
    6: "DEMO · Здоровье и забота",
}

AUTO_CATEGORIES = [4, 8, 11]
DIGITAL_CATEGORIES = [6, 9, 10, 14, 20]
FAMILY_CATEGORIES = [7, 15, 16, 17, 19, 21]
LIFESTYLE_CATEGORIES = [5, 18, 20]
TRAVEL_CATEGORIES = [22]


def load_rules() -> dict:
    data_rules = DATA_DIR / "offer_rules.json"
    rules_path = data_rules if data_rules.is_file() else DEMO_RULES_PATH
    return json.loads(rules_path.read_text(encoding="utf-8"))


def build_customer_features(
    users: pl.DataFrame,
    transactions: pl.LazyFrame,
    offers: pl.DataFrame,
    eligible_ids: list[int],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    valid_baseline = transactions.filter(
        pl.col("error").is_null()
        & (pl.col("ts") < "2025-01-01")
        & pl.col("category_id").is_in(eligible_ids)
    )

    user_stats = (
        valid_baseline.group_by("user_id")
        .agg(
            pl.when(pl.col("amount_rub") > 0)
            .then(pl.col("amount_rub"))
            .otherwise(0.0)
            .sum()
            .alias("purchase_spend"),
            pl.when(pl.col("amount_rub") < 0)
            .then(-pl.col("amount_rub"))
            .otherwise(0.0)
            .sum()
            .alias("refund_spend"),
            pl.when(pl.col("amount_rub") > 0)
            .then(1)
            .otherwise(0)
            .sum()
            .alias("tx_count"),
            pl.when((pl.col("amount_rub") > 0) & (pl.col("channel") == "Online"))
            .then(1)
            .otherwise(0)
            .sum()
            .alias("online_tx_count"),
        )
        .collect()
    )

    baseline_user_category = (
        valid_baseline.filter(pl.col("amount_rub") > 0)
        .group_by(["user_id", "category_id"])
        .agg(
            pl.col("amount_rub").sum().alias("spend_rub"),
            pl.len().alias("n_tx"),
        )
        .collect()
    )

    group_spend = baseline_user_category.group_by("user_id").agg(
        pl.when(pl.col("category_id").is_in(AUTO_CATEGORIES))
        .then(pl.col("spend_rub"))
        .otherwise(0.0)
        .sum()
        .alias("auto_spend"),
        pl.when(pl.col("category_id").is_in(DIGITAL_CATEGORIES))
        .then(pl.col("spend_rub"))
        .otherwise(0.0)
        .sum()
        .alias("digital_spend"),
        pl.when(pl.col("category_id").is_in(FAMILY_CATEGORIES))
        .then(pl.col("spend_rub"))
        .otherwise(0.0)
        .sum()
        .alias("family_spend"),
        pl.when(pl.col("category_id").is_in(LIFESTYLE_CATEGORIES))
        .then(pl.col("spend_rub"))
        .otherwise(0.0)
        .sum()
        .alias("lifestyle_spend"),
        pl.when(pl.col("category_id").is_in(TRAVEL_CATEGORIES))
        .then(pl.col("spend_rub"))
        .otherwise(0.0)
        .sum()
        .alias("travel_spend"),
    )

    top_category = (
        baseline_user_category.sort(
            ["user_id", "spend_rub"], descending=[False, True]
        )
        .group_by("user_id", maintain_order=True)
        .first()
        .select(["user_id", pl.col("category_id").alias("top_category_id")])
    )

    baseline_monthly = baseline_user_category.select(
        "user_id",
        "category_id",
        (pl.col("spend_rub") / 12.0).alias("baseline_monthly_spend"),
    )

    campaign_spend = (
        transactions.filter(
            pl.col("error").is_null()
            & (pl.col("amount_rub") > 0)
            & (pl.col("ts") >= "2025-01-01")
            & (pl.col("ts") < "2025-10-01")
            & pl.col("category_id").is_in(eligible_ids)
        )
        .with_columns(pl.col("ts").str.slice(0, 7).alias("month"))
        .group_by(["user_id", "month", "category_id"])
        .agg(pl.col("amount_rub").sum().alias("campaign_spend"))
        .collect()
    )

    response = (
        offers.join(
            campaign_spend,
            on=["user_id", "month", "category_id"],
            how="left",
        )
        .join(baseline_monthly, on=["user_id", "category_id"], how="left")
        .with_columns(
            pl.col("campaign_spend").fill_null(0.0),
            pl.col("baseline_monthly_spend").fill_null(0.0),
        )
        .with_columns(
            (
                (pl.col("campaign_spend") - pl.col("baseline_monthly_spend"))
                / (pl.col("baseline_monthly_spend") + 500.0)
            )
            .clip(-0.5, 1.5)
            .alias("relative_response")
        )
        .group_by("user_id")
        .agg(pl.col("relative_response").mean())
        .with_columns(
            ((pl.col("relative_response") + 0.5) / 2.0)
            .clip(0.0, 1.0)
            .alias("cashback_response")
        )
        .select(["user_id", "cashback_response"])
    )

    features = (
        users.join(user_stats, on="user_id", how="left")
        .join(group_spend, on="user_id", how="left")
        .join(top_category, on="user_id", how="left")
        .join(response, on="user_id", how="left")
        .with_columns(
            pl.col("purchase_spend").fill_null(0.0),
            pl.col("refund_spend").fill_null(0.0),
            pl.col("tx_count").fill_null(0),
            pl.col("online_tx_count").fill_null(0),
            pl.col("auto_spend").fill_null(0.0),
            pl.col("digital_spend").fill_null(0.0),
            pl.col("family_spend").fill_null(0.0),
            pl.col("lifestyle_spend").fill_null(0.0),
            pl.col("travel_spend").fill_null(0.0),
            pl.col("cashback_response").fill_null(0.35),
        )
        .with_columns(
            (pl.col("purchase_spend") / 12.0).alias("monthly_spend"),
            pl.when(pl.col("tx_count") > 0)
            .then(pl.col("purchase_spend") / pl.col("tx_count"))
            .otherwise(0.0)
            .alias("average_check"),
            pl.when(pl.col("tx_count") > 0)
            .then(pl.col("online_tx_count") / pl.col("tx_count"))
            .otherwise(0.0)
            .alias("online_share"),
            pl.when((pl.col("purchase_spend") + pl.col("refund_spend")) > 0)
            .then(
                pl.col("refund_spend")
                / (pl.col("purchase_spend") + pl.col("refund_spend"))
            )
            .otherwise(0.0)
            .alias("refund_share"),
        )
        .with_columns(
            pl.when(pl.col("purchase_spend") > 0)
            .then(pl.col("auto_spend") / pl.col("purchase_spend"))
            .otherwise(0.0)
            .alias("auto_share"),
            pl.when(pl.col("purchase_spend") > 0)
            .then(pl.col("digital_spend") / pl.col("purchase_spend"))
            .otherwise(0.0)
            .alias("digital_share"),
            pl.when(pl.col("purchase_spend") > 0)
            .then(pl.col("family_spend") / pl.col("purchase_spend"))
            .otherwise(0.0)
            .alias("family_share"),
            pl.when(pl.col("purchase_spend") > 0)
            .then(pl.col("lifestyle_spend") / pl.col("purchase_spend"))
            .otherwise(0.0)
            .alias("lifestyle_share"),
            pl.when(pl.col("purchase_spend") > 0)
            .then(pl.col("travel_spend") / pl.col("purchase_spend"))
            .otherwise(0.0)
            .alias("travel_share"),
        )
    )

    premium_condition = (pl.col("segment") == "premium") | (
        (pl.col("segment") == "affluent")
        & (pl.col("travel_share") >= 0.02)
        & (pl.col("monthly_spend") >= 50_000)
    )
    health_condition = (pl.col("income_kind") == "pension") | (
        pl.col("age_at_window_end") >= 60
    )
    auto_condition = (pl.col("has_car").fill_null(0) == 1) & (
        pl.col("auto_share") >= 0.04
    )
    family_condition = (pl.col("children_under18").fill_null(0) > 0) & (
        pl.col("family_share") >= 0.08
    )
    digital_condition = (
        (pl.col("age_at_window_end") < 40) & (pl.col("online_share") >= 0.25)
    ) | (pl.col("digital_share") >= 0.18)
    lifestyle_condition = pl.col("lifestyle_share") >= 0.12

    features = features.with_columns(
        pl.when(premium_condition)
        .then(pl.lit(5))
        .when(health_condition)
        .then(pl.lit(6))
        .when(auto_condition)
        .then(pl.lit(1))
        .when(family_condition)
        .then(pl.lit(3))
        .when(digital_condition)
        .then(pl.lit(2))
        .when(lifestyle_condition)
        .then(pl.lit(4))
        .otherwise(pl.lit(0))
        .alias("segment_id")
    )

    segment_lookup = pl.DataFrame(
        {
            "segment_id": list(SEGMENT_NAMES),
            "segment_name": list(SEGMENT_NAMES.values()),
        }
    )
    return features.join(segment_lookup, on="segment_id", how="left"), baseline_user_category


def build_profiles(
    features: pl.DataFrame,
    baseline_user_category: pl.DataFrame,
    categories: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    customer_segments = features.select(
        "user_id",
        "segment_id",
        "segment_name",
        pl.col("monthly_spend").round(2),
        pl.col("tx_count").cast(pl.Int64).alias("transaction_count"),
        pl.col("average_check").round(2),
        "income_rub_year",
        pl.col("top_category_id").cast(pl.Int64),
        pl.col("online_share").round(6),
        pl.col("refund_share").round(6),
        pl.col("cashback_response").round(6),
    ).sort("user_id")

    segment_category = (
        baseline_user_category.join(
            customer_segments.select(["user_id", "segment_id"]),
            on="user_id",
            how="inner",
        )
        .group_by(["segment_id", "category_id"])
        .agg(
            (pl.col("spend_rub").sum() / 12.0).alias("baseline_monthly_spend"),
            pl.col("user_id").n_unique().alias("category_users_count"),
        )
    )

    favorite_rows = (
        segment_category.sort(
            ["segment_id", "baseline_monthly_spend"],
            descending=[False, True],
        )
        .group_by("segment_id", maintain_order=True)
        .head(3)
        .join(categories.select(["category_id", "name"]), on="category_id")
    )
    favorites: dict[int, list[str]] = defaultdict(list)
    for row in favorite_rows.iter_rows(named=True):
        favorites[int(row["segment_id"])].append(str(row["name"]))
    favorite_frame = pl.DataFrame(
        {
            "segment_id": list(SEGMENT_NAMES),
            "favorite_categories": [
                ", ".join(favorites[segment_id]) for segment_id in SEGMENT_NAMES
            ],
        }
    )

    segment_profiles = (
        features.group_by(["segment_id", "segment_name"])
        .agg(
            pl.len().alias("users_count"),
            pl.col("age_at_window_end").mean().alias("avg_age"),
            pl.col("income_rub_year").mean().alias("avg_income"),
            pl.col("monthly_spend").mean().alias("avg_monthly_spend"),
            pl.col("tx_count").mean().alias("avg_transaction_count"),
            pl.col("average_check").mean().alias("avg_check"),
            pl.col("online_share").mean().alias("online_share"),
            pl.col("cashback_response")
            .mean()
            .alias("previous_cashback_response"),
        )
        .join(favorite_frame, on="segment_id", how="left")
        .select(
            "segment_id",
            "segment_name",
            "users_count",
            pl.col("avg_age").round(2),
            pl.col("avg_income").round(2),
            pl.col("avg_monthly_spend").round(2),
            pl.col("avg_transaction_count").round(2),
            pl.col("avg_check").round(2),
            "favorite_categories",
            pl.col("online_share").round(6),
            pl.col("previous_cashback_response").round(6),
        )
        .sort("segment_id")
    )
    return customer_segments, segment_profiles, segment_category


def build_predictions(
    segment_profiles: pl.DataFrame,
    segment_category: pl.DataFrame,
    categories: pl.DataFrame,
    rules: dict,
) -> pl.DataFrame:
    segment_category_lookup = {
        (int(row["segment_id"]), int(row["category_id"])): row
        for row in segment_category.iter_rows(named=True)
    }
    segment_total_monthly = {
        int(row["segment_id"]): float(row["avg_monthly_spend"])
        * int(row["users_count"])
        for row in segment_profiles.iter_rows(named=True)
    }
    segment_response = {
        int(row["segment_id"]): float(row["previous_cashback_response"])
        for row in segment_profiles.iter_rows(named=True)
    }
    segment_users = {
        int(row["segment_id"]): int(row["users_count"])
        for row in segment_profiles.iter_rows(named=True)
    }

    horizon = int(rules["evaluation_horizon_months"])
    rates = [int(rate) for rate in rules["rate_grid_pct"]]
    prediction_rows: list[dict] = []

    for segment_id in sorted(segment_users):
        total_monthly = max(segment_total_monthly[segment_id], 1.0)
        response = segment_response[segment_id]
        for category in categories.filter(pl.col("eligible") == 1).iter_rows(
            named=True
        ):
            category_id = int(category["category_id"])
            aggregate = segment_category_lookup.get((segment_id, category_id))
            if aggregate is None:
                continue

            baseline_monthly = float(aggregate["baseline_monthly_spend"])
            baseline_spend = baseline_monthly * horizon
            affinity = min(1.0, 5.0 * baseline_monthly / total_monthly)
            jitter = (((segment_id + 1) * 31 + category_id * 17) % 17 - 8) / 100.0
            synthetic_potential = max(
                0.25, 0.55 + 0.80 * response + 0.50 * affinity + jitter
            )
            category_users = int(aggregate["category_users_count"])
            confidence = min(0.95, 0.55 + 0.05 * math.log1p(category_users))

            for rate in rates:
                if rate > int(category["r_max_pct"]):
                    continue
                rate_effect = 1.0 - math.exp(-rate / 2.5)
                uplift_fraction = min(1.5, synthetic_potential * rate_effect)
                uplift_rub = baseline_spend * uplift_fraction
                expected_spend = baseline_spend + uplift_rub
                cashback_cost = baseline_spend * rate / 100.0
                expected_revenue = float(category["m_c"]) * uplift_rub
                expected_profit = expected_revenue - 0.70 * cashback_cost

                prediction_rows.append(
                    {
                        "segment_id": segment_id,
                        "category_id": category_id,
                        "category_name": str(category["name"]),
                        "rate_pct": rate,
                        "users_count": segment_users[segment_id],
                        "baseline_spend": round(baseline_spend, 2),
                        "expected_spend": round(expected_spend, 2),
                        "uplift_rub": round(uplift_rub, 2),
                        "uplift_pct": round(100.0 * uplift_fraction, 4),
                        "cashback_cost": round(cashback_cost, 2),
                        "category_margin": round(float(category["m_c"]), 6),
                        "expected_revenue": round(expected_revenue, 2),
                        "expected_profit": round(expected_profit, 2),
                        "confidence": round(confidence, 6),
                    }
                )

    return pl.DataFrame(prediction_rows).sort(
        ["segment_id", "category_id", "rate_pct"]
    )


def select_offers(
    predictions: pl.DataFrame,
    segment_profiles: pl.DataFrame,
    budget_limit: float,
    max_categories: int,
) -> pl.DataFrame:
    best_by_pair = (
        predictions.filter(
            (pl.col("cashback_cost") > 0) & (pl.col("expected_profit") > 0)
        )
        .with_columns(
            (pl.col("expected_profit") / pl.col("cashback_cost")).alias(
                "efficiency"
            )
        )
        .sort(
            ["segment_id", "category_id", "expected_profit"],
            descending=[False, False, True],
        )
        .group_by(["segment_id", "category_id"], maintain_order=True)
        .first()
    )

    candidates_by_segment: dict[int, list[dict]] = defaultdict(list)
    for row in best_by_pair.sort("efficiency", descending=True).iter_rows(named=True):
        candidates_by_segment[int(row["segment_id"])].append(row)

    selected: list[dict] = []
    selected_pairs: set[tuple[int, int]] = set()
    per_segment: dict[int, int] = defaultdict(int)
    budget_used = 0.0

    # Сначала пытаемся дать по одному предложению каждому сегменту.
    for segment_id in sorted(candidates_by_segment):
        for candidate in candidates_by_segment[segment_id]:
            cost = float(candidate["cashback_cost"])
            if budget_used + cost <= budget_limit:
                selected.append(candidate)
                selected_pairs.add((segment_id, int(candidate["category_id"])))
                per_segment[segment_id] += 1
                budget_used += cost
                break

    # Затем заполняем оставшийся бюджет самыми эффективными предложениями.
    all_candidates = sorted(
        (row for rows in candidates_by_segment.values() for row in rows),
        key=lambda row: float(row["efficiency"]),
        reverse=True,
    )
    for candidate in all_candidates:
        segment_id = int(candidate["segment_id"])
        pair = (segment_id, int(candidate["category_id"]))
        cost = float(candidate["cashback_cost"])
        if pair in selected_pairs or per_segment[segment_id] >= max_categories:
            continue
        if budget_used + cost > budget_limit:
            continue
        selected.append(candidate)
        selected_pairs.add(pair)
        per_segment[segment_id] += 1
        budget_used += cost

    segment_names = {
        int(row["segment_id"]): str(row["segment_name"])
        for row in segment_profiles.iter_rows(named=True)
    }
    rows = [
        {
            "segment_id": int(row["segment_id"]),
            "segment_name": segment_names[int(row["segment_id"])],
            "category_id": int(row["category_id"]),
            "category_name": str(row["category_name"]),
            "rate_pct": int(row["rate_pct"]),
            "users_count": int(row["users_count"]),
            "baseline_spend": round(float(row["baseline_spend"]), 2),
            "expected_uplift_rub": round(float(row["uplift_rub"]), 2),
            "expected_uplift_pct": round(float(row["uplift_pct"]), 4),
            "budget_cost": round(float(row["cashback_cost"]), 2),
            "expected_profit": round(float(row["expected_profit"]), 2),
        }
        for row in selected
    ]
    if not rows:
        raise RuntimeError("Не удалось подобрать ни одного DEMO-предложения")
    return pl.DataFrame(rows).sort(["segment_id", "category_id"])


def main() -> None:
    print("ВНИМАНИЕ: создаются синтетические DEMO-прогнозы, не результат ML.")
    rules = load_rules()
    users = pl.read_parquet(DATA_DIR / "users.parquet")
    categories = pl.read_parquet(DATA_DIR / "categories.parquet")
    offers = pl.read_parquet(DATA_DIR / "offers_log.parquet")
    transactions = pl.scan_parquet(DATA_DIR / "transactions.parquet")
    eligible_ids = (
        categories.filter(pl.col("eligible") == 1)["category_id"].to_list()
    )

    features, baseline_user_category = build_customer_features(
        users, transactions, offers, eligible_ids
    )
    customer_segments, segment_profiles, segment_category = build_profiles(
        features, baseline_user_category, categories
    )
    predictions = build_predictions(
        segment_profiles, segment_category, categories, rules
    )

    annual_organic_spend = float(features["purchase_spend"].sum())
    budget_limit = (
        float(rules["budget_share_of_organic_spend"])
        * int(rules["evaluation_horizon_months"])
        * annual_organic_spend
        / 12.0
    )
    selected_offers = select_offers(
        predictions,
        segment_profiles,
        budget_limit,
        int(rules["max_categories_per_client_month"]),
    )

    selected_segment_ids = set(selected_offers["segment_id"].to_list())
    users_with_offers = int(
        segment_profiles.filter(pl.col("segment_id").is_in(selected_segment_ids))[
            "users_count"
        ].sum()
    )
    budget_used = float(selected_offers["budget_cost"].sum())
    summary = {
        "users_total": users.height,
        "users_with_offers": users_with_offers,
        "segments_count": segment_profiles.height,
        "budget_limit": round(budget_limit, 2),
        "budget_used": round(budget_used, 2),
        "budget_used_pct": round(100.0 * budget_used / budget_limit, 4),
        "expected_uplift_rub": round(
            float(selected_offers["expected_uplift_rub"].sum()), 2
        ),
        "expected_profit": round(float(selected_offers["expected_profit"].sum()), 2),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    customer_segments.write_parquet(ARTIFACTS_DIR / "customer_segments.parquet")
    segment_profiles.write_parquet(ARTIFACTS_DIR / "segment_profiles.parquet")
    predictions.write_parquet(ARTIFACTS_DIR / "uplift_predictions.parquet")
    selected_offers.write_parquet(ARTIFACTS_DIR / "selected_offers.parquet")
    (ARTIFACTS_DIR / "summary_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"customer_segments: {customer_segments.height} строк")
    print(f"segment_profiles: {segment_profiles.height} строк")
    print(f"uplift_predictions: {predictions.height} строк")
    print(f"selected_offers: {selected_offers.height} строк")
    print(
        f"DEMO-бюджет: {summary['budget_used']:,.2f} / "
        f"{summary['budget_limit']:,.2f} руб. "
        f"({summary['budget_used_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
