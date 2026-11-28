-- +goose Up
CREATE VIEW dashboard.selected_offer_economics AS
SELECT
    offer.segment_name,
    offer.category_name,
    prediction.baseline_spend,
    prediction.expected_spend,
    prediction.uplift_rub,
    prediction.expected_revenue,
    prediction.cashback_cost
FROM dashboard.selected_offers AS offer
JOIN dashboard.uplift_predictions AS prediction
    USING (segment_id, category_id, rate_pct);

CREATE OR REPLACE VIEW dashboard.selected_offer_revenue AS
SELECT segment_name, category_name, expected_revenue
FROM dashboard.selected_offer_economics;

-- +goose Down
CREATE OR REPLACE VIEW dashboard.selected_offer_revenue AS
SELECT
    offer.segment_name,
    offer.category_name,
    prediction.expected_revenue
FROM dashboard.selected_offers AS offer
JOIN dashboard.uplift_predictions AS prediction
    USING (segment_id, category_id, rate_pct);

DROP VIEW dashboard.selected_offer_economics;
