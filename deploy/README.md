# Superset для хакатона

Локальный Superset 5.0.0 + PostgreSQL 16 в Docker.

## Запуск

```bash
cd deploy
docker compose up -d
```

Первый запуск занимает 1–3 минуты: скачивается образ, накатываются миграции.
Готовность проверить так:

```bash
curl -s http://localhost:8088/health
# {"status": "OK"}
```

## Доступ

- URL: http://localhost:8088
- Логин: `admin`
- Пароль: `admin`

## Базы

| Что | Host | Port | Database | User / Password |
|---|---|---|---|---|
| Метаданные Superset | localhost | 5433 | `superset` | `superset` / `superset` |
| Витрины хакатона | localhost | 5433 | `cashback` | `superset` / `superset` |

Подключение к витринам уже зарегистрировано в Superset:
**Settings → Database Connections → `Cashback DWH`**.

Строка подключения для внешних инструментов (psql, DBeaver, Go):

```
postgresql://superset:superset@localhost:5433/cashback
```

## Загрузка данных

CSV в PostgreSQL:

```bash
psql postgresql://superset:superset@localhost:5433/cashback \
  -c "\copy users FROM 'data/raw/users.csv' CSV HEADER"
```

Дальше в Superset: **Datasets → + Dataset → Cashback DWH → нужная таблица**.

## Остановка

```bash
docker compose down        # контейнеры
docker compose down -v     # вместе с данными
```

## Файлы

- `docker-compose.yml` — Postgres + Superset.
- `superset_config.py` — конфиг Superset (русская локаль, нативные фильтры).
- `init-db.sql` — создаёт базу `cashback`.
- `.env` — секретный ключ, в git не попадает.
