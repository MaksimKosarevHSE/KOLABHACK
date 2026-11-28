FROM apache/superset:6.0.0

USER root

RUN . /app/.venv/bin/activate \
    && uv pip install --no-cache psycopg2-binary

COPY superset_config.py /app/pythonpath/superset_config.py

USER superset

