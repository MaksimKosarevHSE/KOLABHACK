-- +goose Up
CREATE SCHEMA IF NOT EXISTS dashboard AUTHORIZATION cashback;

-- Контракт ML → PostgreSQL → Superset. Денежные значения хранятся в рублях.
CREATE TABLE IF NOT EXISTS dashboard.customer_segments (
    user_id BIGINT PRIMARY KEY,
    segment_id INTEGER NOT NULL,
    segment_name TEXT NOT NULL,
    monthly_spend NUMERIC(18, 2),
    transaction_count INTEGER,
    average_check NUMERIC(18, 2),
    income_rub_year NUMERIC(18, 2),
    top_category_id INTEGER,
    online_share NUMERIC(10, 6),
    refund_share NUMERIC(10, 6),
    cashback_response NUMERIC(18, 6),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dashboard.segment_profiles (
    segment_id INTEGER PRIMARY KEY,
    segment_name TEXT NOT NULL,
    users_count INTEGER NOT NULL,
    avg_age NUMERIC(8, 2),
    avg_income NUMERIC(18, 2),
    avg_monthly_spend NUMERIC(18, 2),
    avg_transaction_count NUMERIC(18, 2),
    avg_check NUMERIC(18, 2),
    favorite_categories TEXT,
    online_share NUMERIC(10, 6),
    previous_cashback_response NUMERIC(18, 6),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dashboard.uplift_predictions (
    segment_id INTEGER NOT NULL,
    category_id INTEGER NOT NULL,
    category_name TEXT NOT NULL,
    rate_pct INTEGER NOT NULL,
    users_count INTEGER NOT NULL,
    baseline_spend NUMERIC(18, 2),
    expected_spend NUMERIC(18, 2),
    uplift_rub NUMERIC(18, 2),
    uplift_pct NUMERIC(18, 6),
    cashback_cost NUMERIC(18, 2),
    category_margin NUMERIC(18, 6),
    expected_revenue NUMERIC(18, 2),
    expected_profit NUMERIC(18, 2),
    confidence NUMERIC(18, 6),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (segment_id, category_id, rate_pct)
);

CREATE TABLE IF NOT EXISTS dashboard.selected_offers (
    segment_id INTEGER NOT NULL,
    segment_name TEXT NOT NULL,
    category_id INTEGER NOT NULL,
    category_name TEXT NOT NULL,
    rate_pct INTEGER NOT NULL,
    users_count INTEGER NOT NULL,
    baseline_spend NUMERIC(18, 2),
    expected_uplift_rub NUMERIC(18, 2),
    expected_uplift_pct NUMERIC(18, 6),
    budget_cost NUMERIC(18, 2),
    expected_profit NUMERIC(18, 2),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (segment_id, category_id)
);

CREATE TABLE IF NOT EXISTS dashboard.summary_metrics (
    snapshot_id INTEGER PRIMARY KEY DEFAULT 1 CHECK (snapshot_id = 1),
    users_total INTEGER NOT NULL,
    users_with_offers INTEGER NOT NULL,
    segments_count INTEGER NOT NULL,
    budget_limit NUMERIC(18, 2) NOT NULL,
    budget_used NUMERIC(18, 2) NOT NULL,
    budget_used_pct NUMERIC(18, 6) NOT NULL,
    expected_uplift_rub NUMERIC(18, 2) NOT NULL,
    expected_profit NUMERIC(18, 2) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- +goose Down

DROP TABLE IF EXISTS dashboard.summary_metrics;

DROP TABLE IF EXISTS dashboard.selected_offers;

DROP TABLE IF EXISTS dashboard.uplift_predictions;

DROP TABLE IF EXISTS dashboard.segment_profiles;

DROP TABLE IF EXISTS dashboard.customer_segments;

DROP SCHEMA IF EXISTS dashboard;
