# Итоговые паркеты с эффектом акции

Файлы создаёт `offer_effect.py`:

```powershell
cd EDA
python offer_effect.py
```

На выходе два паркета в `../data`:

- `offer_effect.parquet` — эффект по каждой паре «клиент × категория»;
- `offer_effect_by_category.parquet` — сводка по категориям для дашборда.

---

## `data/offer_effect.parquet`

**Гранулярность:** одна строка = пара «клиент × категория», по которой была хотя бы одна акция в 2025 году.
**Строк:** 11 076 | **клиентов:** 1 518 | **категорий:** 22.

| Колонка | Тип | Что значит |
|---|---|---|
| `user_id` | Int64 | клиент |
| `category_id` | Int64 | категория кешбэка |
| `slug` | String | техническое имя категории (`fastfood`, `taxi`, …) |
| `name` | String | название категории на русском |
| `rate_pct` | Float64 | средняя ставка акции за месяцы действия, % (может быть дробной: 1,33 — если в разные месяцы были 1% и 2%) |
| `n_offer_months` | UInt32 | сколько месяцев в этой категории действовала акция (1–5; у 8 816 пар — 1 месяц) |
| `before_spend_monthly` | Float64 | среднемесячные траты в категории за **весь 2024** (акций не было), ₽ |
| `after_spend_monthly` | Float64 | среднемесячные траты в **месяцы акции**, ₽ |
| `expected_spend_monthly` | Float64 | сколько клиент потратил бы **без акции**: траты в те же календарные месяцы 2024 × рост категории у клиентов без акции |
| `delta_spend_monthly` | Float64 | `after − before`, ₽/мес (сырая дельта) |
| `delta_adjusted_monthly` | Float64 | `after − expected`, ₽/мес (чистый эффект акции) |
| `uplift_pct` | Float64 | `after / before − 1`, сырой относительный рост; **null**, если в 2024 трат не было (212 пар) |
| `adjusted_uplift_pct` | Float64 | `after / expected − 1`, эффект сверх обычного роста категории; **null**, если базы нет (2 710 пар) |
| `direction` | String | `increase` / `decrease` / `flat` / `no_baseline` — по `adjusted_uplift_pct` с порогом ±5% |
| `before_n_tx_monthly` | Float64 | среднее число операций в месяц в 2024 |
| `after_n_tx_monthly` | Float64 | среднее число операций в месяц в период акции |
| `before_avg_check` | Float64 | средний чек до акции, ₽ |
| `after_avg_check` | Float64 | средний чек в период акции, ₽ |
| `after_cashback_monthly` | Float64 | среднемесячный выплаченный кешбэк в период акции, ₽ |
| `extra_spend_per_cashback` | Float64 | `delta_spend_monthly / after_cashback_monthly` — сколько ₽ дополнительного оборота на 1 ₽ кешбэка; **null**, если кешбэк не начислялся (2 630 пар) |

### Как считается «чистый» эффект (DiD)

```
expected = среднее по месяцам акции (траты_2024_в_этот_месяц × рост_категории_в_этот_месяц)
рост_категории = средние траты клиентов БЕЗ акции в 2025 / в 2024 (по категории и календарному месяцу)
adjusted_uplift = after / expected − 1
```

### Распределение `adjusted_uplift_pct`

| Квантиль | Значение |
|---|---:|
| q5 | −100% |
| q25 | −43% |
| медиана | +45% |
| q75 | +211% |
| q95 | +1 091% |

Среднее +424% — тянут выбросы, для выводов используйте медиану.

### Направления

| `direction` | Пар | Доля |
|---|---:|---:|
| increase | 5 150 | 46,5% |
| decrease | 3 014 | 27,2% |
| no_baseline | 2 710 | 24,5% |
| flat | 202 | 1,8% |

---

## `data/offer_effect_by_category.parquet`

**Гранулярность:** одна строка = категория. **Строк:** 22. Готовая сводка для дашборда.

| Колонка | Тип | Что значит |
|---|---|---|
| `category_id`, `slug`, `name` | — | категория |
| `n_pairs` | UInt32 | сколько пар клиент-категория с акцией |
| `avg_rate` | Float64 | средняя ставка по всем акциям категории, % |
| `median_uplift` | Float64 | медиана `adjusted_uplift_pct` |
| `mean_uplift` | Float64 | среднее `adjusted_uplift_pct` (чувствительно к выбросам) |
| `share_increase` | Float64 | доля пар с ростом > 5% |
| `share_decrease` | Float64 | доля пар с падением > 5% |
| `total_extra_spend_monthly` | Float64 | сумма `delta_adjusted_monthly` по категории, ₽/мес |
| `total_cashback_monthly` | Float64 | сумма выплаченного кешбэка, ₽/мес |
| `extra_spend_per_cashback` | Float64 | `total_extra_spend_monthly / total_cashback_monthly` |

**Лидеры по медианному эффекту:** fastfood +122%, restaurants +114%, hobby +95%, taxi +72%, auto +67%.
**Аутсайдеры:** health −32%, travel −37%, electronics −100% (в месяцы акции у большинства пар просто не было покупок).

---

## Примеры использования

```python
import polars as pl

e = pl.scan_parquet("../data/offer_effect.parquet")

# где акция дала максимальный прирост в рублях
e.filter(pl.col("direction") == "increase") \
 .sort("delta_adjusted_monthly", descending=True) \
 .select("user_id", "slug", "rate_pct", "delta_adjusted_monthly", "adjusted_uplift_pct") \
 .head(10).collect()

# сводка по категориям
e.group_by("slug").agg(
    pl.len().alias("n"),
    pl.col("adjusted_uplift_pct").median().alias("median_uplift"),
    pl.col("delta_adjusted_monthly").sum().alias("extra_rub"),
).sort("median_uplift", descending=True).collect()

# клиенты, у которых акция сработала лучше всего (кандидаты на повтор)
e.group_by("user_id").agg(
    pl.col("delta_adjusted_monthly").sum().alias("total_extra"),
    pl.col("adjusted_uplift_pct").median().alias("median_uplift"),
).sort("total_extra", descending=True).head(20).collect()
```

## Оговорки

- `before` — среднее за 12 месяцев 2024, а `expected` — по тем же календарным месяцам, что и акция. Поэтому `uplift_pct` и `adjusted_uplift_pct` могут сильно расходиться: это нормально, второй показатель корректнее.
- `no_baseline` — не «нулевой эффект», а отсутствие базы для сравнения (в 2024 в эти месяцы не было трат). Для моделей такие пары лучше исключать или помечать отдельно.
- `total_extra_spend_monthly` и `total_cashback_monthly` — **за месяц**, а не за квартал; для бюджета на 3 месяца умножьте на 3.
- `rate_pct` — среднее по месяцам акции, поэтому значения дробные; исходные ставки всегда из сетки 1/2/3/5/7/10.
