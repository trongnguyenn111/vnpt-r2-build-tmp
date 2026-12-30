FROM --platform=linux/amd64 python:3.12-slim-bookworm
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /harness
ENV PYTHONPATH=/harness PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 LANG=C.UTF-8
COPY dreamlight /harness/dreamlight
COPY submission.json /harness/submission.json
