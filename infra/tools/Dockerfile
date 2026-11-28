FROM python:3.12-slim

WORKDIR /workspace

COPY infra/tools/requirements.txt /tmp/dashboard-requirements.txt

RUN pip install --no-cache-dir -r /tmp/dashboard-requirements.txt
