import os

SECRET_KEY = os.environ["SUPERSET_SECRET_KEY"]

# Метаданные Superset живут в базе superset.
SQLALCHEMY_DATABASE_URI = (
    "postgresql+psycopg2://superset:superset@postgres:5432/superset"
)
SQLALCHEMY_TRACK_MODIFICATIONS = False

# Локальный запуск по HTTP: без TLS и редиректов на https.
TALISMAN_ENABLED = False
SESSION_COOKIE_SECURE = False
WTF_CSRF_ENABLED = True

FEATURE_FLAGS = {
    "DASHBOARD_NATIVE_FILTERS": True,
    "DASHBOARD_NATIVE_FILTERS_SET": True,
    "DASHBOARD_CROSS_FILTERS": True,
    "HORIZONTAL_FILTER_BAR": True,
    "ENABLE_TEMPLATE_PROCESSING": True,
    "DRILL_TO_DETAIL": True,
    "DRILL_BY": True,
}

BABEL_DEFAULT_LOCALE = "ru"

ROW_LIMIT = 50_000
SUPERSET_WEBSERVER_TIMEOUT = 300
