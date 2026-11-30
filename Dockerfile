# Необязательно: нужен только если позже переедете на VPS.
# Для бесплатного запуска через GitHub Actions Docker не требуется.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Almaty

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY config ./config
COPY archive ./archive

RUN mkdir -p /app/state

HEALTHCHECK --interval=1h --timeout=10s --start-period=5m \
  CMD python -m app.cli status || exit 1

CMD ["python", "-m", "app.cli", "status"]
