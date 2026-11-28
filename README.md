# KOLABHACK

Подбор категорий кешбэка по сегментам клиентов. Пайплайн строит сегменты по
покупкам 2024 года, оценивает эффект предложений по данным января–сентября
2025 года и выбирает категории и ставки на октябрь–декабрь 2025 года.

## Запуск

Нужны Python 3 с модулем `venv` и четыре файла в `data/`:
`users.parquet`, `transactions.parquet`, `categories.parquet`, `offers_log.parquet`.

```bash
make install
make run-all
```

Результат появится в `artifacts/`. Промежуточные файлы и логи каждого запуска
сохраняются в `runs/e2e-*/`. Проверка файлов — `make check-artifacts`, тесты
кода — `make test`.

## Выбор предложений

По умолчанию оптимизатор максимизирует ожидаемый прирост оборота:
`uplift_rub = expected_spend - baseline_spend`. Он выбирает не более трёх
категорий на сегмент, одну ставку на категорию и соблюдает общий бюджет.
Допускаются только разрешённые категории и ставки. Лимит бюджета — 0,25% от
базового оборота по таким категориям за квартал. При такой цели ожидаемая
прибыль может быть отрицательной.

Для выбора по ожидаемой прибыли:

```bash
make run-all OBJECTIVE=profit
```

## Файлы результата

| Файл | Содержание |
|---|---|
| `customer_segments.parquet` | сегмент каждого клиента |
| `segment_profiles.parquet` | сводка по сегментам |
| `uplift_predictions.parquet` | прогноз для каждой пары «сегмент — категория — ставка» |
| `selected_offers.parquet` | выбранные категории и ставки по сегментам |
| `submission.csv` | назначения клиентам: `user_id;category_id;rate_pct` |
| `summary_metrics.json` | бюджет, охват, прогноз прироста оборота и прибыли |

`uplift_validation.csv` и `uplift_validation.json` содержат проверку прогнозов.
Все эффекты в итоговых файлах — прогнозы на IV квартал 2025 года.

## Дашборд

Нужны Docker и Docker Compose. Для расчёта данных и запуска Superset одной командой:

```bash
make start
```

Если `artifacts/` уже готов, достаточно:

```bash
make infra-up
make load-dashboard
make build-dashboard
```

Дашборд: http://localhost:8088/superset/dashboard/personal-cashback/

Остановить сервисы: `make infra-down`.
