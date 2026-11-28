"""Кластеризует клиентов DBSCAN по train-датасету и сохраняет сегменты.

Пайплайн:
    1. читает ../data/train.parquet (одна строка = клиент);
    2. собирает матрицу признаков из выбранных блоков (поведение / профиль / акции);
    3. логарифмирует денежные и счётные признаки, обрезает выбросы по q01/q99,
       заполняет пропуски медианой (+ флаг пропуска), стандартизует,
       кодирует категориальные one-hot;
    4. сжимает пространство PCA (для DBSCAN это важно: в высокой размерности
       плотность размывается и всё превращается в шум);
    5. подбирает eps по «колену» k-расстояния и сетке вокруг него — по силуэту
       среди прогонов с допустимой долей шума (или берёт --eps);
    6. учит DBSCAN, нумерует кластеры по возрастанию трат, строит профили;
    7. сохраняет сегменты, профиль, таблицу подбора eps, модель и графики.

Отличия от cluster_clients.py (KMeans):
    * k не задаётся: число сегментов определяется плотностью;
    * клиенты в разреженных областях попадают в шум — segment=-2
      («нетипичный профиль»), в профиль сегментов они не входят;
    * клиенты без операций, как и раньше, — segment=-1;
    * у DBSCAN нет predict: новый клиент относится к сегменту по ближайшему
      core-клиенту (нужен тот же препроцессинг: log1p -> обрезка -> медианы ->
      scaler -> encoder -> pca), иначе считается шумом.

Что получается на текущих данных (behavior, pca 6): 2 плотных сегмента —
«средние траты» (~95%) и «высокие траты · fuel/convenience» (~3%), шум ~3%.
Это свойство данных: между группами нет разрывов плотности, поэтому DBSCAN
не дробит основную массу на 5 частей, как KMeans. Если нужны более мелкие
сегменты, ослабьте ограничения, например
    --min-samples 5 --min-cluster-share 0.005 --max-noise 0.25
и проверьте размеры кластеров в выводе.

Запуск:
    python cluster_clients_dbscan.py                 # все блоки, eps по сетке
    python cluster_clients_dbscan.py --eps 1.2       # зафиксировать eps
    python cluster_clients_dbscan.py --min-samples 8
    python cluster_clients_dbscan.py --features profile --pca 8
    python cluster_clients_dbscan.py --no-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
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

# segment=-1 — клиенты без операций, segment=-2 — шум DBSCAN.
NOISE_SEGMENT = -2
INACTIVE_SEGMENT = -1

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


def k_distances(space: np.ndarray, min_samples: int) -> np.ndarray:
    """Отсортированные расстояния до min_samples-го соседа — кривая для выбора eps."""
    n_neighbors = min(max(min_samples, 2), len(space))
    neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(space)
    distances, _ = neighbors.kneighbors(space)
    return np.sort(distances[:, -1])


def knee_value(k_dist: np.ndarray) -> float:
    """Колено k-расстояния: точка максимального удаления от хорды кривой."""
    x = np.arange(len(k_dist), dtype=np.float64)
    xs = (x - x[0]) / (x[-1] - x[0])
    ys = (k_dist - k_dist[0]) / (k_dist[-1] - k_dist[0])
    return float(k_dist[int(np.argmax(np.abs(ys - xs)))])


def eps_candidates(knee: float) -> list[float]:
    factors = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0)
    return sorted({round(knee * f, 4) for f in factors})


def run_dbscan(space: np.ndarray, eps: float, min_samples: int) -> tuple[DBSCAN, np.ndarray]:
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    return model, model.fit_predict(space)


def label_summary(space: np.ndarray, labels: np.ndarray) -> dict:
    clustered = labels >= 0
    n_clustered = int(clustered.sum())
    n_clusters = int(labels[clustered].max() + 1) if n_clustered else 0
    sizes = (
        np.bincount(labels[clustered], minlength=n_clusters) if n_clusters else np.array([])
    )
    if n_clusters >= 2 and n_clustered > n_clusters:
        silhouette = float(silhouette_score(space[clustered], labels[clustered]))
    else:
        silhouette = float("nan")
    return {
        "n_clusters": n_clusters,
        "noise_share": 1.0 - n_clustered / len(labels),
        "min_cluster_share": float(sizes.min()) / len(labels) if n_clusters else 0.0,
        "max_cluster_share": float(sizes.max()) / len(labels) if n_clusters else 0.0,
        "silhouette": silhouette,
    }


def choose_eps(
    space: np.ndarray,
    min_samples: int,
    max_noise: float,
    min_cluster_share: float,
    eps_override: float | None,
) -> tuple[float, pl.DataFrame]:
    k_dist = k_distances(space, min_samples)
    knee = knee_value(k_dist)
    candidates = [eps_override] if eps_override is not None else eps_candidates(knee)
    print(f"  колено k-расстояния (min_samples={min_samples}): eps~{knee:.3f}")

    rows = []
    for eps in candidates:
        model, labels = run_dbscan(space, eps, min_samples)
        summary = label_summary(space, labels)
        rows.append({"eps": eps, **summary})
        print(f"  eps={eps:5.3f}  кластеров={summary['n_clusters']:2}  "
              f"шум={summary['noise_share']:5.1%}  "
              f"мин.кластер={summary['min_cluster_share']:5.1%}  "
              f"silhouette={summary['silhouette']:.3f}")
    table = pl.DataFrame(rows)

    if eps_override is not None:
        return eps_override, table

    valid = table.filter(
        (pl.col("n_clusters") >= 2)
        & (pl.col("noise_share") <= max_noise)
        & (pl.col("min_cluster_share") >= min_cluster_share)
        & pl.col("silhouette").is_finite()
    )
    if valid.height:
        best = float(valid.sort("silhouette", descending=True)["eps"][0])
        return best, table

    print(f"  нет варианта с шумом <= {max_noise:.0%} и кластером >= "
          f"{min_cluster_share:.0%} — берём колено eps~{knee:.3f}")
    return knee, table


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
    )


def cluster_distances(space: np.ndarray, segments: np.ndarray, n_clusters: int) -> np.ndarray:
    """Расстояние клиента до центроида своего кластера (у шума — NaN)."""
    distances = np.full(len(segments), np.nan)
    for seg in range(n_clusters):
        mask = segments == seg
        if not mask.any():
            continue
        centroid = space[mask].mean(axis=0)
        distances[mask] = np.linalg.norm(space[mask] - centroid, axis=1)
    return distances


def make_plots(
    coords: np.ndarray,
    segments: np.ndarray,
    stats: pl.DataFrame,
    eps_table: pl.DataFrame,
    out_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = stats["label"].to_list()
    colors = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(9, 6))
    noise = segments == NOISE_SEGMENT
    if noise.any():
        ax.scatter(coords[noise, 0], coords[noise, 1], s=12, alpha=0.5, marker="x",
                   color="0.6", label=f"шум (n={noise.sum()})")
    for seg in range(len(labels)):
        mask = segments == seg
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.7,
                   color=colors(seg % 10), label=f"{seg}: {labels[seg]} (n={mask.sum()})")
    ax.set_title("Сегменты клиентов DBSCAN (PCA, 2 компоненты)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "clusters_pca_dbscan.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(eps_table["eps"], eps_table["silhouette"], marker="o", color="tab:blue")
    ax1.set_xlabel("eps")
    ax1.set_ylabel("silhouette", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(eps_table["eps"], eps_table["noise_share"], marker="s", color="tab:orange")
    ax2.set_ylabel("доля шума", color="tab:orange")
    ax1.set_title("Подбор eps для DBSCAN")
    fig.tight_layout()
    fig.savefig(out_dir / "clusters_eps_selection.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        # На Windows консоль по умолчанию cp1251 — «₽» в ней не кодируется.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, default=DATA_DIR / "train.parquet")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--features", choices=sorted(FEATURE_SETS), default="behavior",
                        help="какие блоки признаков кластеризовать (по умолчанию поведение)")
    parser.add_argument("--pca", type=float, default=11.0,
                        help="число компонент PCA (>=1) или доля дисперсии (<1); 0 — выключить")
    parser.add_argument("--eps", type=float, default=None,
                        help="радиус соседства; по умолчанию подбирается по k-расстоянию")
    parser.add_argument("--min-samples", type=int, default=10,
                        help="минимум соседей для core-точки (по умолчанию 10)")
    parser.add_argument("--max-noise", type=float, default=0.20,
                        help="допустимая доля шума при автоподборе eps (по умолчанию 0.20)")
    parser.add_argument("--min-cluster-share", type=float, default=0.02,
                        help="минимальная доля клиентов в кластере при автоподборе eps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not args.train.exists():
        parser.error(f"нет файла: {args.train} (сначала запустите build_train.py)")
    if args.min_samples < 2:
        parser.error("--min-samples должен быть >= 2")

    all_clients = pl.read_parquet(args.train)
    inactive = all_clients.filter(pl.col("n_tx_total") == 0)
    df = all_clients.filter(pl.col("n_tx_total") > 0)

    numeric, categorical = select_features(df, args.features)
    if not numeric:
        parser.error("не выбрано ни одного числового признака")

    print(f"train: {all_clients.height:,} клиентов | блок: {args.features}")
    if inactive.height:
        print(f"без операций: {inactive.height} — выносятся в segment {INACTIVE_SEGMENT}, "
              f"в обучении не участвуют")
    print(f"числовых признаков: {len(numeric)} | категориальных: {len(categorical)}")

    matrix, names, params = prepare_matrix(df, numeric, categorical)
    print(f"матрица: {matrix.shape[0]:,} x {matrix.shape[1]} "
          f"(логарифм: {len(params['log'])}, флагов пропусков: {len(params['missing_flags'])})")

    pca = None
    space = matrix
    if args.pca:
        n_components = int(args.pca) if args.pca >= 1 else args.pca
        pca = PCA(n_components=n_components, random_state=args.seed)
        space = pca.fit_transform(matrix)
        print(f"PCA: {space.shape[1]} компонент, объяснено "
              f"{pca.explained_variance_ratio_.sum():.1%} дисперсии")
    params["pca"] = pca

    print("\nподбор eps:" if args.eps is None else "\neps задан вручную:")
    eps, eps_table = choose_eps(
        space, args.min_samples, args.max_noise, args.min_cluster_share, args.eps
    )
    print(f"\nвыбрано eps={eps:.3f}, min_samples={args.min_samples}")

    model, labels = run_dbscan(space, eps, args.min_samples)
    summary = label_summary(space, labels)
    k = summary["n_clusters"]
    if k == 0:
        parser.error("DBSCAN не нашёл ни одного кластера — увеличьте eps или уменьшите "
                     "--min-samples / --pca")

    # Стабильная нумерация: сегмент 0 — самые низкие траты, последний — самые высокие.
    clustered = labels >= 0
    order = (
        pl.DataFrame({"segment": labels[clustered], "spend": df["spend_total"].to_numpy()[clustered]})
        .group_by("segment").agg(pl.col("spend").median())
        .sort("spend")["segment"].to_list()
    )
    remap = {old: new for new, old in enumerate(order)}
    segments = np.array([
        remap[label] if label >= 0 else NOISE_SEGMENT for label in labels
    ], dtype=np.int64)

    distances = cluster_distances(space, segments, k)
    share_cols = category_share_columns(df)

    stats = build_labels(
        df.filter(pl.Series(clustered)), segments[clustered], share_cols
    ).with_columns((pl.col("n_clients") / df.height).alias("share_clients"))

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    segments_path = out_dir / "clients_segments_dbscan.parquet"
    profile_path = out_dir / "segment_profile_dbscan.parquet"
    eps_path = out_dir / "cluster_eps_selection.parquet"
    model_path = out_dir / "cluster_model_dbscan.joblib"

    client_cols = [
        "user_id", "spend_total", "n_tx_total", "avg_check_total", "active_months",
        "share_online", "top_category", "has_offer", "median_adjusted_uplift", "share_increase",
    ]
    clients = df.select(client_cols).with_columns(
        pl.Series("segment", segments),
        pl.Series("distance", distances),
    ).join(
        stats.select("segment", "label", "response_label"), on="segment", how="left"
    ).with_columns(
        pl.when(pl.col("segment") == NOISE_SEGMENT)
        .then(pl.lit("шум (нетипичный профиль)"))
        .otherwise(pl.col("label")).alias("label"),
        pl.when(pl.col("segment") == NOISE_SEGMENT)
        .then(pl.lit("—"))
        .otherwise(pl.col("response_label")).alias("response_label"),
    )
    if inactive.height:
        clients = pl.concat([
            clients,
            inactive.select(client_cols).with_columns(
                pl.lit(INACTIVE_SEGMENT, dtype=pl.Int32).alias("segment"),
                pl.lit(None, dtype=pl.Float64).alias("distance"),
                pl.lit("нет операций").alias("label"),
                pl.lit("—").alias("response_label"),
            ),
        ], how="vertical_relaxed")

    # Кластеры по возрастанию трат, затем шум, затем клиенты без операций.
    clients = clients.with_columns(
        pl.when(pl.col("segment") >= 0).then(pl.col("segment"))
        .when(pl.col("segment") == NOISE_SEGMENT).then(pl.lit(10_000))
        .otherwise(pl.lit(10_001)).alias("_order")
    ).sort(["_order", "spend_total"], descending=[False, True]).drop("_order")

    clients.write_parquet(segments_path, compression="zstd")
    stats.write_parquet(profile_path, compression="zstd")
    eps_table.write_parquet(eps_path, compression="zstd")

    joblib.dump(
        {
            "algorithm": "dbscan",
            "features": args.features,
            "numeric": numeric,
            "categorical": categorical,
            "params": params,
            "pca": pca,
            "dbscan": model,
            "eps": eps,
            "min_samples": args.min_samples,
            "noise_segment": NOISE_SEGMENT,
            "inactive_segment": INACTIVE_SEGMENT,
            "labels": stats.select("segment", "label").rows(),
        },
        model_path,
    )

    if not args.no_plots:
        coords = PCA(n_components=2, random_state=args.seed).fit_transform(space)
        make_plots(coords, segments, stats, eps_table, out_dir)

    print(f"\nсегменты -> {segments_path}")
    print(f"профиль  -> {profile_path}")
    print(f"модель   -> {model_path}")
    print(f"подбор eps -> {eps_path}")
    if not args.no_plots:
        print(f"графики  -> {out_dir / 'clusters_pca_dbscan.png'}, "
              f"{out_dir / 'clusters_eps_selection.png'}")

    print(f"\nсегменты: {k} | шум: {summary['noise_share']:.1%} "
          f"({int((segments == NOISE_SEGMENT).sum())} клиентов)")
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
