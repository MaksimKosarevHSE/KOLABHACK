-- +goose Up
CREATE VIEW dashboard.selected_offer_revenue AS
SELECT
    offer.segment_name,
    offer.category_name,
    prediction.expected_revenue
FROM dashboard.selected_offers AS offer
JOIN dashboard.uplift_predictions AS prediction
    USING (segment_id, category_id, rate_pct);

-- +goose Down
DROP VIEW dashboard.selected_offer_revenue;
