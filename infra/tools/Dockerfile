FROM python:3.12-slim

WORKDIR /workspace

COPY requirements.txt /tmp/kolabhack/requirements.txt
COPY data/requirements.txt /tmp/kolabhack/data/requirements.txt

RUN pip install --no-cache-dir -r /tmp/kolabhack/requirements.txt
