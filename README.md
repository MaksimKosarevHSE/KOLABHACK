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

## Запуск

Одна команда устанавливает зависимости, пересчитывает данные, поднимает
PostgreSQL и Superset, загружает таблицы и создаёт дашборд:

```bash
make start
```

После завершения дашборд доступен по адресу
`http://localhost:8088/superset/dashboard/personal-cashback/`.

Все команды выполняются из корня репозитория. `make run-all` использует исходные
Parquet из `data/`: обучает сегментацию по покупкам 2024 года с `k=6`, оценивает
эффект назначений января–сентября 2025 года, подбирает предложения и проверяет
таблицы перед публикацией. Никаких демонстрационных данных не создаётся.
Для первого `make install` нужен системный модуль `python3-venv`.

```bash
make install
make test
make run-all
make check-artifacts
```

Результаты последнего сквозного запуска находятся в `artifacts/`, включая пять
таблиц, описанных выше, и `submission.csv`. Логи и промежуточные файлы каждого
запуска сохраняются отдельно в `runs/e2e-*/`. Повторный `make run-all` публикует
новый результат только после успешной проверки. Цель по умолчанию — суммарный
ожидаемый прирост оборота (`uplift_rub`); для прежней цели максимизации прибыли
передайте `OBJECTIVE=profit` (также доступно `OBJECTIVE=score`).
При выборе по обороту ожидаемая прибыль может быть отрицательной.

Пайплайны можно запускать отдельно. `make run-segmentation` сохраняет модель,
признаки и сегменты в `runs/segmentation/ID`. `make run-uplift` использует
результат сегментации и создаёт прогнозы в `runs/uplift-ID/results`:

```bash
make run-segmentation
make run-uplift SEGMENTATION_RUN=runs/segmentation/ID
make build-artifacts SEGMENTATION_RUN=runs/segmentation/ID \
  UPLIFT_DIR=runs/uplift-ID/results
```

В последних двух командах замените `ID` на имена созданных папок.
`make check-artifacts` проверяет состав, схемы, соответствие клиентов и сегментов,
предложения, бюджет и `submission.csv` в готовой папке `artifacts/`.

## Дашборд

Одна конфигурация инфраструктуры находится в `docker-compose.yaml`:
PostgreSQL, миграции и Superset. Для локального дашборда:

```bash
make infra-up
make load-dashboard
make build-dashboard
```

`make load-dashboard` проверяет таблицы и номинальный бюджет по файлам
из `artifacts/`, затем загружает их в схему `dashboard` PostgreSQL.
Для загрузки достаточно файлов дашборда. Клиентский `submission.csv`
проверяется командой `make check-artifacts`. Параметры подключения заданы в
`configs/env/local/database.env`. `make build-dashboard` создаёт или обновляет
графики в Superset, используя локальные настройки из
`configs/env/docker/superset.env`. Остановка сервисов: `make infra-down`.

## Структура

| Каталог | Назначение |
|---|---|
| `segmentation_pipeline/` | Признаки 2024 года, нормализация, `k=6`, профили и проверка сегментов |
| `uplift_pipeline/` | Панель назначений, оценка эффекта, проверка прогнозов и выбор предложений |
| `full_pipeline/` | Последовательный запуск обоих пайплайнов, сборка и проверка итоговых файлов |
| `dashboard/` | Загрузка таблиц в PostgreSQL и настройка Superset |
| `infra/`, `migrations/`, `configs/` | Единственная конфигурация инфраструктуры и базы |
| `tests/` | Проверки построения признаков, сегментации и валидации |
| `segmentation/`, `EDA/` | Совместимость со старыми сохранёнными моделями сегментации |

Сохранённая модель сегментации и её признаки находятся внутри папки запуска.
Для назначения сегментов той же схеме данных используется
`.venv/bin/python3 -m segmentation_pipeline predict --model MODEL.joblib --features FEATURES.parquet --out RESULT.parquet`.

Сегментация не использует назначения и исходы 2025 года. Поля реакции в
клиентской и сегментной таблицах рассчитываются позже, при адаптации данных
для дашборда, по историческим назначениям. Значения ожидаемого эффекта и
прибыли являются прогнозами на IV квартал, а не наблюдаемыми результатами.
