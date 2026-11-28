"""The campaign chooses incremental turnover under its existing constraints."""

import polars as pl

from dashboard.demo import select_offers as select_demo_offers
from uplift_pipeline.select_offers import optimize


def test_optimizer_maximizes_uplift_with_budget_and_category_limit():
    candidates = pl.DataFrame([
        dict(segment_id=1, category_id=10, rate_pct=1, cost_units=10,
             uplift_rub=100., expected_profit=-5.),
        dict(segment_id=1, category_id=10, rate_pct=2, cost_units=15,
             uplift_rub=120., expected_profit=-10.),
        dict(segment_id=1, category_id=20, rate_pct=1, cost_units=10,
             uplift_rub=20., expected_profit=10.),
    ])

    selected, status = optimize(candidates, budget_units=10, max_categories=1)

    assert status.startswith("Optimal")
    assert selected.select("category_id", "rate_pct").row(0) == (10, 1)
    assert selected.height == 1


def test_demo_selection_uses_uplift_even_when_profit_is_negative():
    predictions = pl.DataFrame([
        dict(segment_id=1, category_id=10, category_name="A", rate_pct=1,
             users_count=1, baseline_spend=100., uplift_rub=100., uplift_pct=100.,
             cashback_cost=10., expected_profit=-5.),
        dict(segment_id=1, category_id=20, category_name="B", rate_pct=1,
             users_count=1, baseline_spend=100., uplift_rub=20., uplift_pct=20.,
             cashback_cost=10., expected_profit=10.),
    ])
    profiles = pl.DataFrame({"segment_id": [1], "segment_name": ["S"]})

    selected = select_demo_offers(predictions, profiles, budget_limit=10., max_categories=1)

    assert selected["category_id"].to_list() == [10]
    assert selected["expected_uplift_rub"].to_list() == [100.]
