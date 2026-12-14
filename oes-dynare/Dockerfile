# OES Dynare service: GNU Octave + Dynare (both GPL) behind a small FastAPI app.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        octave octave-statistics dynare \
        python3 python3-venv ca-certificates util-linux \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.29"
# Octave runs as this user, with no home folder and no write access outside its temporary folder.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin dynare
WORKDIR /srv
COPY app.py runner.m ./
ENV OES_DYNARE_USER=dynare
# Render sets PORT; 10000 is its default.
CMD ["sh", "-c", "/opt/venv/bin/uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
