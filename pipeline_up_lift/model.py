"""Estimate quarterly candidate outcomes from a randomized monthly panel."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

RATES = (1, 2, 3, 5, 7, 10)
COLUMNS = ("segment_id category_id category_name rate_pct users_count baseline_spend "
           "expected_spend uplift_rub uplift_pct cashback_cost category_margin "
           "expected_revenue expected_profit confidence").split()


def values(frame, name):
    return frame[name].to_numpy()


def features(frame, others=None):
    month = values(frame, "month")
    season = frame.select([f"season_spend_{m:02}" for m in range(1, 13)]).to_numpy()
    return np.column_stack((
        values(frame, "category_id"), values(frame, "base_spend"), values(frame, "base_count"),
        values(frame, "category_share"), values(frame, "active_months"), values(frame, "no_history"),
        season[np.arange(len(frame)), month - 1], np.sin(month * np.pi / 6),
        np.cos(month * np.pi / 6), values(frame, "other_offers") if others is None else others,
    ))


def calendar_differences(frame):
    """Month-specific raw randomized contrasts. Weight months by treated sample size."""
    groups = frame.group_by("category_id", "month", "rate_pct").agg(
        pl.col("net_spend").mean().alias("avg"), pl.len().alias("n"))
    keys = ["category_id", "month"]
    control = groups.filter(pl.col("rate_pct") == 0).select(*keys, pl.col("avg").alias("avg0"))
    return groups.filter(pl.col("rate_pct") > 0).join(control, on=keys).with_columns(
        (pl.col("avg") - pl.col("avg0")).alias("effect"))


class Response:
    def fit(self, train):
        x = features(train)
        rate = values(train, "rate_pct")
        control = rate == 0
        self.organic = HistGradientBoostingRegressor(
            max_iter=110, max_leaf_nodes=19, min_samples_leaf=100, l2_regularization=100,
            categorical_features=[0], early_stopping=False, random_state=41)
        self.organic.fit(x[control], values(train, "net_spend")[control])
        # Predict the refund component separately. The payout base is gross
        # purchases; refunds in the ledger never reverse an award.
        self.refunds = clone(self.organic)
        self.refunds.fit(x[control], values(train, "refunds")[control])
        # Shift controlled predictions back to the monetary outcome scale before fitting
        # a joint dose-response surface. Costs of simultaneous categories enter the
        # background model through the randomized number of other offers.
        self.category_ids = np.unique(x[:, 0])
        organic = self.organic.predict(x)
        self.typical = {c: max(100., np.mean(organic[x[:, 0] == c])) for c in self.category_ids}
        treated = ~control
        categories = x[treated, 0]
        scale = np.array([self.typical[c] for c in categories])
        self.response = Ridge(alpha=28., fit_intercept=False)
        self.response.fit(self.design(categories, organic[treated], rate[treated]),
                          (values(train, "net_spend")[treated] - organic[treated]) / scale)

        contrast = calendar_differences(train)
        pooled = contrast.group_by("category_id", "rate_pct").agg(
            ((pl.col("effect") * pl.col("n")).sum() / pl.col("n").sum()).alias("effect"))
        self.benchmark = {(c, r): v for c, r, v in pooled.iter_rows()}

        # Factor converts successful gross purchases to the observed award base;
        # this allows for ledger payouts attached to failed transactions.
        exposure = train.filter(pl.col("rate_pct") > 0).with_columns(
            (100 * pl.col("cashback_rub") / pl.col("rate_pct")).alias("payout_base"))
        overall = exposure["payout_base"].sum() / max(1., exposure["gross_spend"].sum())
        self.payout_factor = {}
        for c, gross, payout in exposure.group_by("category_id").agg(
                pl.col("gross_spend").sum(), pl.col("payout_base").sum()).iter_rows():
            prior = 30 * self.typical[c]
            self.payout_factor[c] = (payout + prior * overall) / max(1., gross + prior)
        self.payout_default = overall
        self.residuals = train.select("user_id", "category_id", "month", "rate_pct").with_columns(
            pl.Series("residual", values(train, "net_spend") - organic))
        return self

    def design(self, cat, base, rates):
        # Common monotone basis functions, with unconstrained coefficients, allow
        # negative/nonmonotone responses. Category interactions borrow across doses.
        rate = np.asarray(rates) + np.zeros_like(base)
        level = np.clip(base / np.array([self.typical[c] for c in cat]), 0, 8)
        dose = rate / 5
        shared = np.column_stack((np.ones(len(cat)), dose, np.sqrt(dose)))
        category = (cat[:, None] == self.category_ids).astype(float)
        dose_indicator = (rate[:, None] == np.asarray(RATES)).astype(float)
        return np.column_stack((shared, shared * level[:, None], category, category * dose[:, None],
                                category * level[:, None], category * (dose * level)[:, None],
                                dose_indicator, dose_indicator * level[:, None]))

    def predict(self, candidates, rate, method, organic, refunds):
        category = values(candidates, "category_id")
        rates = np.broadcast_to(rate, len(category))
        if method == "regression":
            effect = self.response.predict(self.design(category, organic, rates)) * np.array(
                [self.typical[c] for c in category])
        else:
            effect = np.array([self.benchmark.get((c, r), 0.) for c, r in zip(category, rates)])
        offered = organic + effect
        payout = np.maximum(offered + refunds, 0.) * rates / 100 * np.array([
            self.payout_factor.get(c, self.payout_default) for c in category])
        return offered, payout

    def standalone_base(self, frame):
        x = features(frame, others=np.zeros(len(frame)))
        return self.organic.predict(x), np.maximum(self.refunds.predict(x), 0.)


def clustered_se(frame, col):
    """SE of a row mean with repeated months clustered by customer."""
    if frame.height < 2 or frame["user_id"].n_unique() < 2:
        return None
    grouped = frame.group_by("user_id").agg((pl.col(col) - frame[col].mean()).sum().alias("score"))
    g = grouped.height
    return float(np.sqrt(g / (g - 1) * np.sum(values(grouped, "score") ** 2)) / frame.height)


def validate(train, test, pairs):
    model = Response().fit(train)
    contrast = calendar_differences(test)
    # Score category-specific effects on the complete population available at the
    # cutoff. Actual assignments and outcomes enter only holdout evaluation.
    isolated_contrasts = calendar_differences(test.filter(pl.col("other_offers") == 0))
    records = []
    payout = {"regression": [], "benchmark": []}
    for c, r in pairs:
        sub = test.filter(pl.col("category_id") == c)
        rate = values(sub, "rate_pct")
        months = values(sub, "month")
        treated = rate == r
        if not treated.any():
            continue
        ctrl = rate == 0
        emp = contrast.filter((pl.col("category_id") == c) & (pl.col("rate_pct") == r))
        obs = np.average(values(emp, "effect"), weights=values(emp, "n"))
        # Sum both arms' influence contributions within customer before computing SE.
        scores = np.zeros(len(sub))
        for month in np.unique(months[treated]):
            in_month = months == month
            t, z = in_month & treated, in_month & ctrl
            y = values(sub, "net_spend")
            scores[t] = (y[t] - y[t].mean()) / treated.sum()
            scores[z] = -(y[z] - y[z].mean()) * t.sum() / (treated.sum() * z.sum())
        influence = sub.select("user_id").with_columns(pl.Series("s", scores)).group_by(
            "user_id").agg(pl.col("s").sum())
        g = influence.height
        se = float(np.sqrt(np.sum(values(influence, "s") ** 2) * g / (g - 1)))
        row = dict(category_id=c, rate_pct=r, assigned=int(treated.sum()), observed_effect_rub=obs,
                   cluster_se_rub=se)
        base, refunds = model.standalone_base(sub)
        iso = isolated_contrasts.filter((pl.col("category_id") == c) & (pl.col("rate_pct") == r))
        isolated_n = iso["n"].sum()
        row["isolated_assigned"] = isolated_n
        row["isolated_observed_effect_rub"] = (np.average(values(iso, "effect"), weights=values(iso, "n"))
                                               if isolated_n else None)
        for method in payout:
            offered, pred_cost = model.predict(sub, r, method, base, refunds)
            # The benchmark observations weight calendar months by assignments.
            row[method] = float(sum((offered[months == m] - base[months == m]).mean() * n
                                    for m, n in emp.select("month", "n").iter_rows()) / treated.sum())
            row["isolated_" + method] = (float(sum((offered[months == m] - base[months == m]).mean() * n
                for m, n in iso.select("month", "n").iter_rows()) / isolated_n) if isolated_n else None)
            payout[method].append((pred_cost[treated], values(sub, "cashback_rub")[treated]))
        records.append(row)
    comparison = pl.DataFrame(records)
    usable = comparison.filter(pl.col("assigned") >= 20)
    isolated = comparison.filter(pl.col("isolated_assigned") >= 10)
    metrics = {}
    for method, parts in payout.items():
        pred, actual = [np.concatenate(x) for x in zip(*parts)]
        diff = values(usable, method) - values(usable, "observed_effect_rub")
        weights = values(usable, "assigned")
        metrics[method] = {
            "effect_weighted_rmse_rub_per_user_month": float(np.sqrt(np.average(diff**2, weights=weights))),
            "isolated_effect_weighted_rmse_rub_per_user_month": (float(np.sqrt(np.average(
                (values(isolated, "isolated_" + method) - values(isolated, "isolated_observed_effect_rub"))**2,
                weights=values(isolated, "isolated_assigned")))) if isolated.height else None),
            "payout_mae_rub_per_assignment": float(np.mean(abs(pred - actual))),
            "payout_actual_rub": float(actual.sum()), "payout_predicted_rub": float(pred.sum()),
        }
    selected = min(metrics, key=lambda k: metrics[k]["effect_weighted_rmse_rub_per_user_month"])
    report = dict(train_months=[1, 6], validation_months=[7, 9], train_assignments=int(
        train.filter(pl.col("rate_pct") > 0).height), validation_assignments=int(
        test.filter(pl.col("rate_pct") > 0).height), supported_pairs=usable.height,
        isolated_pairs_min_10=isolated.height, isolated_assigned_scored=int(isolated["isolated_assigned"].sum()),
        min_assignments=20, median_cluster_se_rub_per_user_month=usable["cluster_se_rub"].median(),
        simultaneous_assignments_validation=test.filter(
            (pl.col("rate_pct") > 0) & (pl.col("other_offers") > 0)).height,
        metrics=metrics, selected=selected)
    return selected, report, comparison


def final_predictions(train, cohorts, pairs, categories, method):
    model = Response().fit(train)
    # Use only fixed 2024 features in the future grid. September outcomes are
    # discarded before the three monthly prediction scenarios are constructed.
    fixed = train.filter(pl.col("month") == 9).drop(
        "month", "rate_pct", "other_offers", "cashback_rub", "net_spend", "gross_spend",
        "refunds", "purchase_count")
    future = fixed.join(pl.DataFrame({"month": [10, 11, 12]}), how="cross")
    base, refunds = model.standalone_base(future)
    future = future.with_columns(pl.Series("organic", base), pl.Series("predicted_refunds", refunds))
    totals = future.select("user_id", "category_id", "organic").join(cohorts, on="user_id",
        validate="m:1").group_by("segment_id", "category_id").agg(
        pl.col("organic").sum().alias("baseline_spend"), pl.col("user_id").n_unique().alias("users_count"))
    residuals = model.residuals.join(cohorts, on="user_id", validate="m:1")
    results = []
    for c, r in pairs:
        sub = future.filter(pl.col("category_id") == c)
        base = values(sub, "organic")
        refunds = values(sub, "predicted_refunds")
        offered, payout = model.predict(sub, r, method, base, refunds)
        group = sub.select("user_id", "organic").with_columns(
            pl.Series("offered", offered), pl.Series("cost", payout)).join(
            cohorts, on="user_id", validate="m:1").group_by("segment_id").agg(
            pl.col("offered").sum().alias("expected_spend"), pl.col("cost").sum().alias("cashback_cost"))
        group = group.join(totals.filter(pl.col("category_id") == c), on="segment_id", validate="1:1")
        active = residuals.filter((pl.col("category_id") == c) & (pl.col("rate_pct") == r))
        controls = residuals.filter((pl.col("category_id") == c) & (pl.col("rate_pct") == 0))
        pooled_scale = max(model.typical[c], active["residual"].std() or 0., controls["residual"].std() or 0.)
        for row in group.iter_rows(named=True):
            segment = row["segment_id"]
            arm = active.filter(pl.col("segment_id") == segment)
            ref = controls.filter(pl.col("segment_id") == segment)
            assigned_users = arm["user_id"].n_unique()
            treated_se = clustered_se(arm, "residual") or 0.
            control_se = clustered_se(ref, "residual") or 0.
            # A pooled dispersion floor prevents tiny samples and repeated months
            # from looking more certain simply because their sample variance is zero.
            se = np.sqrt(max(treated_se**2, pooled_scale**2 / max(1, assigned_users))
                         + max(control_se**2, pooled_scale**2 / max(1, ref["user_id"].n_unique())))
            row.update(category_id=c, rate_pct=r, confidence=assigned_users / (assigned_users + 20)
                       / (1 + se / model.typical[c]))
            results.append(row)
    predictions = pl.DataFrame(results).join(categories.select("category_id",
        pl.col("name").alias("category_name"), pl.col("m_c").alias("category_margin")), on="category_id")
    return predictions.with_columns((pl.col("expected_spend") - pl.col("baseline_spend")).alias("uplift_rub")
        ).with_columns(pl.when(pl.col("baseline_spend") != 0).then(
            100 * pl.col("uplift_rub") / pl.col("baseline_spend")).alias("uplift_pct"),
            (pl.col("category_margin") * pl.col("uplift_rub")).alias("expected_revenue")
        ).with_columns((pl.col("expected_revenue") - pl.col("cashback_cost")).alias("expected_profit")
        ).select(COLUMNS).sort("segment_id", "category_id", "rate_pct")


def run(data, panel_path, artifacts):
    panel = pl.read_parquet(panel_path).sort("user_id", "category_id", "month")
    categories = pl.read_parquet(data / "categories.parquet").filter(pl.col("eligible") == 1)
    pairs = [(c, r) for c, maximum in categories.select("category_id", "r_max_pct").iter_rows()
             for r in RATES if r <= maximum]
    selected, report, comparison = validate(panel.filter(pl.col("month") <= 6),
                                            panel.filter(pl.col("month") > 6), pairs)
    cohorts = pl.read_parquet(data / "clients_segments.parquet", columns=["user_id", "segment"]).rename(
        {"segment": "segment_id"})
    users = pl.read_parquet(data / "users.parquet", columns=["user_id"])
    if cohorts.null_count().row(0) != (0, 0) or cohorts["user_id"].n_unique() != cohorts.height or (
        users.height != users["user_id"].n_unique() or sorted(users["user_id"]) != sorted(cohorts["user_id"])
    ):
        raise ValueError("users and non-null cohort labels must cover identical, unique customers")
    pred = final_predictions(panel, cohorts, pairs, categories, selected)
    artifacts.mkdir(parents=True, exist_ok=True)
    comparison.sort("category_id", "rate_pct").write_csv(artifacts / "uplift_validation.csv")
    (artifacts / "uplift_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pred.write_parquet(artifacts / "uplift_predictions.parquet")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.panel, args.artifacts)
