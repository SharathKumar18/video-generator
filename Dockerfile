FROM python:3.11-slim

ARG INSTALL_ZIPVOICE=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN if [ "$INSTALL_ZIPVOICE" = "1" ]; then \
      python -m venv /opt/zipvoice \
      && /opt/zipvoice/bin/python -m pip install --no-cache-dir "zipvoice==0.1.0"; \
    fi

COPY app.py .
COPY static/ static/
COPY templates/ templates/
COPY docs/ docs/

RUN useradd --create-home app \
    && mkdir -p /tmp/video-generator-data \
    && chown -R app:app /app /tmp/video-generator-data

USER app
ENV DATA_DIR=/tmp/video-generator-data \
    ZIPVOICE_PYTHON=/opt/zipvoice/bin/python
EXPOSE 10000

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 120 app:app"]
