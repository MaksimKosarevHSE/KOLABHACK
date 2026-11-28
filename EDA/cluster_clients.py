"""Кластеризует клиентов по train-датасету и сохраняет сегменты.

Пайплайн:
    1. читает ../data/train.parquet (одна строка = клиент);
    2. собирает матрицу признаков из выбранных блоков (поведение / профиль / акции);
    3. логарифмирует денежные и счётные признаки, обрезает выбросы по q01/q99,
       заполняет пропуски медианой (+ флаг пропуска), стандартизует,
       кодирует категориальные one-hot;
    4. подбирает k по силуэту (или берёт --k);
    5. учит KMeans, нумерует сегменты по возрастанию трат, строит профили;
    6. сохраняет сегменты, профиль, таблицу подбора k, модель и графики.

Запуск:
    python cluster_clients.py                    # все блоки, k по силуэту
    python cluster_clients.py --k 5              # зафиксировать число сегментов
    python cluster_clients.py --features behavior
    python cluster_clients.py --features profile
    python cluster_clients.py --features response
    python cluster_clients.py --no-plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Скрипты лежат в EDA/, данные — в ../data. Пути не зависят от текущей папки.
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

BEHAVIOR_NUMERIC = [
    "n_tx_total",
    "spend_total",
    "avg_check_total",
    "check_std_total",
    "active_months",
    "share_online",
    "share_nfc",
    "n_cities",
    "spend_per_month",
    "tx_per_month",
    "refund_share",
]

PROFILE_NUMERIC = [
    "age",
    "income_rub_year",
    "total_debt_rub",
    "num_cards",
    "children_under18",
    "real_estate_count",
    "has_dacha",
    "has_car",
    "has_pet",
    "tenure_years",
    "is_salary_client",
    "has_deposit",
    "uses_app",
    "push_opt_in",
    "credit_score",
]

PROFILE_CATEGORICAL = [
    "gender",
    "income_kind",
    "employment_type",
    "education_level",
    "marital_status",
    "housing_type",
    "segment",
]

RESPONSE_NUMERIC = [
    "has_offer",
    "n_offer_categories",
    "n_offer_months_total",
    "avg_offer_rate",
    "median_adjusted_uplift",
    "share_increase",
    "share_decrease",
    "total_extra_spend_monthly",
    "total_cashback_monthly",
    "extra_spend_per_cashback",
]

# Признаки с тяжёлым правым хвостом: логарифмируем перед масштабированием.
LOG_COLUMNS = {
    "n_tx_total",
    "spend_total",
    "avg_check_total",
    "check_std_total",
    "spend_per_month",
    "tx_per_month",
    "income_rub_year",
    "total_debt_rub",
    "n_offer_months_total",
    "total_extra_spend_monthly",
    "total_cashback_monthly",
}

FEATURE_SETS = {
    "behavior": (BEHAVIOR_NUMERIC, []),
    "profile": (BEHAVIOR_NUMERIC + PROFILE_NUMERIC, PROFILE_CATEGORICAL),
    "response": (BEHAVIOR_NUMERIC + RESPONSE_NUMERIC, []),
    "all": (
        BEHAVIOR_NUMERIC + PROFILE_NUMERIC + RESPONSE_NUMERIC,
        PROFILE_CATEGORICAL,
    ),
}


NON_CATEGORY_SHARES = {"share_online", "share_nfc", "share_increase", "share_decrease"}


def category_share_columns(df: pl.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("share_") and c not in NON_CATEGORY_SHARES)


def select_features(df: pl.DataFrame, feature_set: str) -> tuple[list[str], list[str]]:
    numeric, categorical = FEATURE_SETS[feature_set]
    shares = category_share_columns(df)
    numeric = list(dict.fromkeys(c for c in numeric + shares if c in df.columns))
    categorical = [c for c in categorical if c in df.columns]
    return numeric, categorical


def prepare_matrix(
    df: pl.DataFrame, numeric: list[str], categorical: list[str]
) -> tuple[np.ndarray, list[str], dict]:
    """Возвращает матрицу, имена признаков и параметры препроцессинга."""
    values = df.select([pl.col(c).cast(pl.Float64) for c in numeric]).to_numpy()
    params: dict = {"numeric": numeric, "categorical": categorical, "log": [], "median": {},
                    "clip_low": {}, "clip_high": {}, "missing_flags": []}

    # 1. Логарифм тяжёлых хвостов (только неотрицательные значения).
    for j, col in enumerate(numeric):
        if col in LOG_COLUMNS and np.nanmin(values[:, j]) >= 0:
            values[:, j] = np.log1p(values[:, j])
            params["log"].append(col)

    # 2. Флаги пропусков + заполнение медианой.
    flag_columns = []
    for j, col in enumerate(numeric):
        column = values[:, j]
        if np.isnan(column).any():
            flag_columns.append(np.isnan(column).astype(np.float64))
            params["missing_flags"].append(f"{col}_is_missing")
            median = float(np.nanmedian(column))
            params["median"][col] = median
            values[:, j] = np.where(np.isnan(column), median, column)

    # 3. Обрезка выбросов по q01/q99.
    for j, col in enumerate(numeric):
        column = values[:, j]
        low, high = np.quantile(column, [0.01, 0.99])
        params["clip_low"][col] = float(low)
        params["clip_high"][col] = float(high)
        values[:, j] = np.clip(column, low, high)

    numeric_part = (
        np.column_stack([values, *flag_columns]) if flag_columns else values
    )

    # 4. Категориальные: пропуск -> "missing", one-hot.
    if categorical:
        cat_frame = np.column_stack([
            df[col].cast(pl.String).fill_null("missing").to_numpy() for col in categorical
        ]).astype(object)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        cat_part = encoder.fit_transform(cat_frame)
        cat_names = encoder.get_feature_names_out(categorical).tolist()
    else:
        encoder = None
        cat_part = np.empty((len(df), 0))
        cat_names = []

    params["encoder"] = encoder

    matrix = np.hstack([numeric_part, cat_part])
    names = numeric + params["missing_flags"] + cat_names

    # 5. Стандартизация.
    scaler = StandardScaler()
    matrix = scaler.fit_transform(matrix)
    params["scaler"] = scaler
    params["feature_names"] = names
    return matrix, names, params


def choose_k(
    matrix: np.ndarray, k_min: int, k_max: int, seed: int
) -> tuple[int, pl.DataFrame]:
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = model.fit_predict(matrix)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(matrix, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            }
        )
        print(f"  k={k:2}  silhouette={rows[-1]['silhouette']:.3f}  "
              f"CH={rows[-1]['calinski_harabasz']:.0f}  DB={rows[-1]['davies_bouldin']:.2f}")
    table = pl.DataFrame(rows)
    best = int(table.sort("silhouette", descending=True)["k"][0])
    return best, table


def spend_level(value: float, q33: float, q66: float) -> str:
    if value <= q33:
        return "низкие"
    if value <= q66:
        return "средние"
    return "высокие"


def build_labels(
    df: pl.DataFrame, segments: np.ndarray, share_cols: list[str]
) -> pl.DataFrame:
    """Считает профиль сегментов и человекочитаемые названия."""
    q33, q66 = df["spend_total"].quantile(0.33), df["spend_total"].quantile(0.66)
    labeled = df.with_columns(pl.Series("segment", segments))
    slugs = [c.removeprefix("share_") for c in share_cols]

    share_means = {
        row["segment"]: row
        for row in labeled.group_by("segment")
        .agg([pl.col(c).mean().alias(c) for c in share_cols])
        .iter_rows(named=True)
    }

    stats = labeled.group_by("segment").agg(
        pl.len().alias("n_clients"),
        pl.col("spend_total").median().alias("median_spend"),
        pl.col("spend_total").mean().alias("mean_spend"),
        pl.col("n_tx_total").median().alias("median_n_tx"),
        pl.col("avg_check_total").median().alias("median_check"),
        pl.col("active_months").median().alias("median_active_months"),
        pl.col("share_online").mean().alias("mean_online"),
        pl.col("share_nfc").mean().alias("mean_nfc"),
        pl.col("n_cities").mean().alias("mean_cities"),
        pl.col("age").mean().alias("mean_age"),
        pl.col("income_rub_year").median().alias("median_income"),
        pl.col("credit_score").mean().alias("mean_credit_score"),
        pl.col("has_offer").mean().alias("share_with_offer"),
        pl.col("n_offer_categories").mean().alias("mean_offer_categories"),
        pl.col("median_adjusted_uplift").median().alias("median_uplift"),
        pl.col("share_increase").mean().alias("mean_share_increase"),
        pl.col("share_decrease").mean().alias("mean_share_decrease"),
        pl.col("total_extra_spend_monthly").sum().alias("extra_spend_monthly"),
        pl.col("total_cashback_monthly").sum().alias("cashback_monthly"),
    ).sort("segment")

    overall_net = (df["share_increase"].mean() or 0) - (df["share_decrease"].mean() or 0)
    labels, responses, tops, top3 = [], [], [], []
    for row in stats.iter_rows(named=True):
        seg = row["segment"]
        means = share_means[seg]
        ranked = sorted(slugs, key=lambda s: means[f"share_{s}"], reverse=True)
        level = spend_level(row["median_spend"], q33, q66)
        online = row["mean_online"] or 0
        nfc = row["mean_nfc"] or 0
        if online >= 0.5:
            channel = "онлайн"
        elif nfc >= 0.5:
            channel = "NFC"
        elif online + nfc >= 0.5:
            channel = "смешанный"
        else:
            channel = "офлайн"
        net_response = (row["mean_share_increase"] or 0) - (row["mean_share_decrease"] or 0)
        if net_response > overall_net + 0.03:
            response = "отклик выше среднего"
        elif net_response < overall_net - 0.03:
            response = "отклик ниже среднего"
        else:
            response = "средний отклик"
        labels.append(f"{level} траты · {ranked[0]} · {channel}")
        responses.append(response)
        tops.append(ranked[0])
        top3.append(", ".join(f"{s} {means[f'share_{s}']:.0%}" for s in ranked[:3]))

    return stats.with_columns(
        pl.Series("label", labels),
        pl.Series("response_label", responses),
        pl.Series("top_category", tops),
        pl.Series("top_categories", top3),
        (pl.col("n_clients") / df.height).alias("share_clients"),
    )


def make_plots(
    coords: np.ndarray, segments: np.ndarray, stats: pl.DataFrame, k_table: pl.DataFrame, out_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = stats["label"].to_list()
    colors = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(9, 6))
    for seg in range(len(labels)):
        mask = segments == seg
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.7,
                   color=colors(seg % 10), label=f"{seg}: {labels[seg]} (n={mask.sum()})")
    ax.set_title("Сегменты клиентов (PCA, 2 компоненты)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "clusters_pca.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(k_table["k"], k_table["silhouette"], marker="o", color="tab:blue")
    ax1.set_xlabel("k")
    ax1.set_ylabel("silhouette", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(k_table["k"], k_table["inertia"], marker="s", color="tab:orange")
    ax2.set_ylabel("inertia", color="tab:orange")
    ax1.set_title("Подбор числа сегментов")
    fig.tight_layout()
    fig.savefig(out_dir / "clusters_k_selection.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, default=DATA_DIR / "train.parquet")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--features", choices=sorted(FEATURE_SETS), default="behavior",
                        help="какие блоки признаков кластеризовать (по умолчанию поведение)")
    parser.add_argument("--pca", type=float, default=15.0,
                        help="число компонент PCA (>=1) или доля дисперсии (<1); 0 — выключить")
    parser.add_argument("--k", type=int, default=None, help="число сегментов; по умолчанию по силуэту")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not args.train.exists():
        parser.error(f"нет файла: {args.train} (сначала запустите build_train.py)")

    all_clients = pl.read_parquet(args.train)
    inactive = all_clients.filter(pl.col("n_tx_total") == 0)
    df = all_clients.filter(pl.col("n_tx_total") > 0)

    numeric, categorical = select_features(df, args.features)
    if not numeric:
        parser.error("не выбрано ни одного числового признака")

    print(f"train: {all_clients.height:,} клиентов | блок: {args.features}")
    if inactive.height:
        print(f"без операций: {inactive.height} — выносятся в segment -1, в обучении не участвуют")
    print(f"числовых признаков: {len(numeric)} | категориальных: {len(categorical)}")

    matrix, names, params = prepare_matrix(df, numeric, categorical)
    print(f"матрица: {matrix.shape[0]:,} x {matrix.shape[1]} "
          f"(логарифм: {len(params['log'])}, флагов пропусков: {len(params['missing_flags'])})")

    pca = None
    space = matrix
    if args.pca:
        n_components = int(args.pca) if args.pca >= 1 else args.pca
        for i in range(n_components):
            pca = PCA(n_components=i, random_state=args.seed)
            space = pca.fit_transform(matrix)
            print(f"PCA: {space.shape[1]} компонент, объяснено "
                f"{pca.explained_variance_ratio_.sum():.1%} дисперсии")
    params["pca"] = pca

    if args.k is None:
        print("\nподбор k:")
        k, k_table = choose_k(space, args.k_min, args.k_max, args.seed)
    else:
        k = args.k
        k_table = pl.DataFrame()
    print(f"\nвыбрано k={k}")

    model = KMeans(n_clusters=k, n_init=40, random_state=args.seed)
    segments = model.fit_predict(space)
    distances = model.transform(space)[np.arange(len(segments)), segments]

    # Стабильная нумерация: сегмент 0 — самые низкие траты, последний — самые высокие.
    order = (
        pl.DataFrame({"segment": segments, "spend": df["spend_total"].to_numpy()})
        .group_by("segment").agg(pl.col("spend").median())
        .sort("spend")["segment"].to_list()
    )
    remap = {old: new for new, old in enumerate(order)}
    segments = np.array([remap[s] for s in segments])
    centroids = np.zeros_like(model.cluster_centers_)
    for old, new in remap.items():
        centroids[new] = model.cluster_centers_[old]
    model.cluster_centers_ = centroids
    model.labels_ = segments

    share_cols = category_share_columns(df)
    stats = build_labels(df, segments, share_cols)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    segments_path = out_dir / "clients_segments.parquet"
    profile_path = out_dir / "segment_profile.parquet"
    k_path = out_dir / "cluster_k_selection.parquet"
    model_path = out_dir / "cluster_model.joblib"

    client_cols = [
        "user_id", "spend_total", "n_tx_total", "avg_check_total", "active_months",
        "share_online", "top_category", "has_offer", "median_adjusted_uplift", "share_increase",
    ]
    clients = df.select(client_cols).with_columns(
        pl.Series("segment", segments),
        pl.Series("distance", distances),
    ).join(
        stats.select("segment", "label", "response_label"), on="segment", how="left"
    )
    if inactive.height:
        clients = pl.concat([
            clients,
            inactive.select(client_cols).with_columns(
                pl.lit(-1, dtype=pl.Int32).alias("segment"),
                pl.lit(None, dtype=pl.Float64).alias("distance"),
                pl.lit("нет операций").alias("label"),
                pl.lit("—").alias("response_label"),
            ),
        ], how="vertical_relaxed")
    clients = clients.sort(["segment", "spend_total"], descending=[False, True])

    clients.write_parquet(segments_path, compression="zstd")
    stats.write_parquet(profile_path, compression="zstd")
    if k_table.height:
        k_table.write_parquet(k_path, compression="zstd")

    joblib.dump(
        {
            "features": args.features,
            "numeric": numeric,
            "categorical": categorical,
            "params": params,
            "pca": pca,
            "kmeans": model,
            "labels": stats.select("segment", "label").rows(),
        },
        model_path,
    )

    if not args.no_plots:
        coords = PCA(n_components=2, random_state=args.seed).fit_transform(space)
        make_plots(coords, segments, stats, k_table if k_table.height else pl.DataFrame(
            {"k": [k], "silhouette": [silhouette_score(space, segments)], "inertia": [model.inertia_]}
        ), out_dir)

    print(f"\nсегменты -> {segments_path}")
    print(f"профиль  -> {profile_path}")
    print(f"модель   -> {model_path}")
    if k_table.height:
        print(f"подбор k -> {k_path}")
    if not args.no_plots:
        print(f"графики  -> {out_dir / 'clusters_pca.png'}, {out_dir / 'clusters_k_selection.png'}")

    print("\nсегменты:")
    for row in stats.iter_rows(named=True):
        print(f"  {row['segment']}: {row['label']:38} n={row['n_clients']:4} "
              f"({row['share_clients']:5.1%})  медиана трат {row['median_spend']:,.0f} ₽  "
              f"uplift {row['median_uplift'] if row['median_uplift'] is not None else float('nan'):+.0%}  "
              f"{row['response_label']}")
    print("\nтоп категорий внутри сегмента:")
    for row in stats.iter_rows(named=True):
        print(f"  {row['segment']}: {row['top_categories']}")


if __name__ == "__main__":
    main()
