# EDA: пайплайн и кластеризация

## Периоды (data/offer_rules.json)

| Период | Месяцы | Использование |
|---|---|---|
| История | 2024-01..2024-12 | baseline, бюджет (`s0` = средние траты за 2024) |
| Кампании | 2025-01..2025-09 | `offers_log`, обучение отклику |
| Оценка | 2025-10..2025-12 | данных нет, кэшбэк считаем сами |

Горизонт оценки **не попадает ни в один сплит, train или расчёт эффекта**. За это отвечает `horizon.py`: `drop_evaluation()` вызывается в `split_dataset.py`, `agg_data.py` и `build_train.py`; `offer_effect.py` ограничен списком `MONTHS` (2024 + 2025-01..09).

## Порядок запуска

```powershell
cd EDA
python build_dataset.py
python filter_dataset.py
python split_dataset.py
python agg_data.py
python agg_data.py --format wide
python offer_effect.py
python build_train.py
python cluster_clients.py --features behavior --pca 6 --k 5
python cluster_clients_dbscan.py --features behavior --pca 6   # альтернатива: DBSCAN
```

Все пути считаются от `EDA/`, данные лежат в `../data`.

## build_train.py

Собирает `data/train.parquet`: **1 строка = клиент** (1 535 строк, 72 колонки).

| Блок | Колонки |
|---|---|
| ключ | `user_id` |
| профиль | `gender`, `age`, `income_rub_year`, `total_debt_rub`, `num_cards`, `children_under18`, `employment_type`, `education_level`, `marital_status`, `housing_type`, `segment`, `credit_score`, `tenure_years`, … |
| поведение | `spend_total`, `n_tx_total`, `avg_check_total`, `check_std_total`, `active_months`, `spend_per_month`, `tx_per_month`, `share_online`, `share_nfc`, `n_cities`, `n_refunds`, `refund_share`, `share_<category>` (24), `top_category` |
| акции | `has_offer`, `n_offer_categories`, `n_offer_months_total`, `avg_offer_rate`, `median_adjusted_uplift`, `share_increase`, `share_decrease`, `total_extra_spend_monthly`, `total_cashback_monthly`, `extra_spend_per_cashback` |

Источники: `users`, `dataset_filtered`, `offer_effect`, `categories`.
Пропуски не заполняются — это делает кластеризатор.

## cluster_clients.py

```powershell
python cluster_clients.py --features behavior --pca 6 --k 5
```

| Опция | Смысл |
|---|---|
| `--features behavior` | траты, чеки, каналы, доли категорий (рекомендуется) |
| `--features profile` | поведение + демография |
| `--features response` | поведение + реакция на акции |
| `--features all` | всё вместе |
| `--pca 6` | 6 компонент; `0` — выключить; `<1` — доля дисперсии |
| `--k 5` | число сегментов; без флага — подбор по силуэту на `--k-min..--k-max` |
| `--k-min 3 --k-max 10` | диапазон подбора |
| `--seed 42` | воспроизводимость |
| `--no-plots` | без PNG |

Выходы:

| Файл | Что внутри |
|---|---|
| `data/clients_segments.parquet` | `user_id`, `segment`, `label`, `distance` + ключевые метрики; `segment=-1` — клиенты без операций |
| `data/segment_profile.parquet` | профиль сегментов: размер, медианы трат/чеков, каналы, демография, uplift, топ-3 категории |
| `data/cluster_k_selection.parquet` | `k`, `inertia`, `silhouette`, `calinski_harabasz`, `davies_bouldin` |
| `data/cluster_model.joblib` | `scaler`, `encoder`, `pca`, `kmeans`, параметры препроцессинга |
| `data/clusters_pca.png` | сегменты в первых двух компонентах |
| `data/clusters_k_selection.png` | silhouette и inertia по k |

## Рекомендуемые гиперпараметры

| Параметр | Значение | Почему |
|---|---|---|
| `--features` | `behavior` | профиль и акции добавляют шум; их лучше описывать внутри сегментов |
| `--pca` | `6` | 24 доли категорий сильно коррелируют; PCA убирает шум, объясняет ~49% дисперсии |
| `--k` | `5` | пик силуэта (~0.27), минимальный сегмент ~3% (51 клиент) |
| `n_init` | `50` | стабильные центроиды (в скрипте 20; поднять при финальном прогоне) |
| обрезка | `q02/q98` для денег | меньше влияния выбросов, чем `q01/q99` |
| мин. размер | `3%` | не плодить сегменты на 10–15 клиентов |

Запасные варианты: `--k 4` — крупнее и устойчивее; `--k 6` — детальнее, но дробит «поездки» на дешёвые и дорогие.

Если нужны сегменты по реакции на акции: `--features all --pca 8 --k 4`, но `median_adjusted_uplift` и `extra_spend_per_cashback` лучше предварительно перевести в ранги или обрезать по `q05/q95`, иначе KMeans выделяет 1–2 клиента с экстремальным uplift в отдельный кластер.

## cluster_clients_dbscan.py

Тот же пайплайн, но кластеризация DBSCAN: число сегментов задаётся плотностью, а не `--k`.

```powershell
python cluster_clients_dbscan.py --features behavior --pca 6
```

| Опция | Смысл |
|---|---|
| `--features behavior` | те же блоки, что у `cluster_clients.py` |
| `--pca 6` | по умолчанию 6: в высокой размерности плотность размывается |
| `--eps 1.2` | радиус соседства; без флага подбирается по «колену» k-расстояния и сетке вокруг него |
| `--min-samples 10` | минимум соседей для core-точки |
| `--max-noise 0.20` | допустимая доля шума при автоподборе eps |
| `--min-cluster-share 0.02` | минимальная доля клиентов в кластере при автоподборе eps |
| `--no-plots` | без PNG |

Выходы (отдельные файлы, KMeans-артефакты не перезаписываются):

| Файл | Что внутри |
|---|---|
| `data/clients_segments_dbscan.parquet` | `user_id`, `segment`, `label`, `distance` + ключевые метрики; `segment=-2` — шум, `-1` — без операций |
| `data/segment_profile_dbscan.parquet` | профиль кластеров (шум в профиль не входит) |
| `data/cluster_eps_selection.parquet` | `eps`, `n_clusters`, `noise_share`, `min/max_cluster_share`, `silhouette` |
| `data/cluster_model_dbscan.joblib` | препроцессинг, `pca`, `dbscan`, `eps`, `min_samples` |
| `data/clusters_pca_dbscan.png` | кластеры и шум в первых двух компонентах |
| `data/clusters_eps_selection.png` | silhouette и доля шума по eps |

`distance` — расстояние до центроида своего кластера в пространстве PCA (у шума `null`).

На текущих данных DBSCAN даёт 2 плотных сегмента (~95% «средние траты» и ~3% «высокие траты · fuel/convenience») и ~3% шума: основная масса клиентов не разделена разрывами плотности. Поэтому KMeans с `--k 5` даёт более дробную картину, а DBSCAN — более устойчивые «ядра».

## Как читать результат

```python
import polars as pl

seg = pl.read_parquet("data/clients_segments.parquet")
prof = pl.read_parquet("data/segment_profile.parquet")

seg.filter(pl.col("segment") == 2).sort("spend_total", descending=True).head(20)
prof.select("segment", "label", "n_clients", "median_spend", "median_uplift", "top_categories")
```

`distance` — расстояние до центроида своего сегмента в пространстве PCA: больше значение — клиент менее типичен для сегмента.

Модель сохранена для инспекции:

```python
import joblib
m = joblib.load("data/cluster_model.joblib")
m["kmeans"].cluster_centers_.shape   # (k, n_components)
m["pca"].explained_variance_ratio_  # вклад компонент
```

Для предсказания новым клиентам нужен тот же препроцессинг: `log1p` → обрезка по сохранённым `clip_low/clip_high` → медианы → `scaler` → `encoder` → `pca` → `kmeans.predict`.
