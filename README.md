# Схемы файлов для `make load-dashboard`

Все файлы должны лежать в директории `artifacts/`. Для таблиц поддерживаются
форматы Parquet и CSV. Все пять файлов обязательны.

## `customer_segments.parquet`

Допустимое альтернативное имя: `customer_segments.csv`.

| Колонка | Содержание |
|---|---|
| `user_id` | ID клиента |
| `segment_id` | ID сегмента |
| `segment_name` | название сегмента |
| `monthly_spend` | средние траты клиента за месяц, руб. |
| `transaction_count` | количество транзакций |
| `average_check` | средний чек, руб. |
| `income_rub_year` | годовой доход клиента, руб. |
| `top_category_id` | ID основной категории клиента |
| `online_share` | доля онлайн-транзакций от 0 до 1 |
| `refund_share` | доля возвратов от 0 до 1 |
| `cashback_response` | показатель реакции клиента на кешбэк |

## `segment_profiles.parquet`

Допустимое альтернативное имя: `segment_profiles.csv`.

| Колонка | Содержание |
|---|---|
| `segment_id` | ID сегмента |
| `segment_name` | название сегмента |
| `users_count` | количество клиентов в сегменте |
| `avg_age` | средний возраст |
| `avg_income` | средний годовой доход, руб. |
| `avg_monthly_spend` | средние месячные траты, руб. |
| `avg_transaction_count` | среднее количество транзакций |
| `avg_check` | средний чек, руб. |
| `favorite_categories` | названия основных категорий |
| `online_share` | средняя доля онлайн-транзакций от 0 до 1 |
| `previous_cashback_response` | средняя реакция на прошлый кешбэк |

## `uplift_predictions.parquet`

Допустимое альтернативное имя: `uplift_predictions.csv`.

Одна строка соответствует комбинации сегмент × категория × ставка.

| Колонка | Содержание |
|---|---|
| `segment_id` | ID сегмента |
| `category_id` | ID категории кешбэка |
| `category_name` | название категории |
| `rate_pct` | ставка кешбэка, % |
| `users_count` | количество клиентов в сегменте |
| `baseline_spend` | ожидаемый оборот без предложения, руб. |
| `expected_spend` | ожидаемый оборот с предложением, руб. |
| `uplift_rub` | ожидаемый прирост оборота, руб. |
| `uplift_pct` | ожидаемый прирост оборота, % |
| `cashback_cost` | стоимость кешбэка, руб. |
| `category_margin` | маржинальность категории |
| `expected_revenue` | ожидаемый дополнительный доход, руб. |
| `expected_profit` | ожидаемый итоговый эффект для банка, руб. |
| `confidence` | показатель уверенности прогноза |

## `selected_offers.parquet`

Допустимое альтернативное имя: `selected_offers.csv`.

Одна строка соответствует выбранному предложению для сегмента.

| Колонка | Содержание |
|---|---|
| `segment_id` | ID сегмента |
| `segment_name` | название сегмента |
| `category_id` | ID выбранной категории |
| `category_name` | название выбранной категории |
| `rate_pct` | выбранная ставка кешбэка, % |
| `users_count` | количество клиентов в сегменте |
| `baseline_spend` | базовый оборот, руб. |
| `expected_uplift_rub` | ожидаемый прирост оборота, руб. |
| `expected_uplift_pct` | ожидаемый прирост оборота, % |
| `budget_cost` | расход бюджета, руб. |
| `expected_profit` | ожидаемый эффект для банка, руб. |

## `summary_metrics.json`

Также поддерживаются `summary_metrics.parquet` и `summary_metrics.csv` с одной
строкой и теми же полями. Для Parquet и CSV дополнительно нужна колонка
`snapshot_id` со значением `1`.

```json
{
  "users_total": 1535,
  "users_with_offers": 1400,
  "segments_count": 6,
  "budget_limit": 383128.15,
  "budget_used": 370000.0,
  "budget_used_pct": 96.57,
  "expected_uplift_rub": 1850000.0,
  "expected_profit": 420000.0
}
```

| Поле | Содержание |
|---|---|
| `snapshot_id` | всегда `1`; только для CSV/Parquet |
| `users_total` | общее количество клиентов |
| `users_with_offers` | количество клиентов с предложениями |
| `segments_count` | количество сегментов |
| `budget_limit` | доступный бюджет, руб. |
| `budget_used` | использованный бюджет, руб. |
| `budget_used_pct` | использованный бюджет, % |
| `expected_uplift_rub` | суммарный ожидаемый прирост оборота, руб. |
| `expected_profit` | суммарный ожидаемый эффект для банка, руб. |
