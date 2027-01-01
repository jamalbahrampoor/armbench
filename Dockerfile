# ArmBench API image: Linux + Python 3.11 + PyBullet + FastAPI + the agent.
#
# Build:  docker build -t armbench .
# Run:    docker run --rm -p 8000:8000 --env-file .env armbench
# Then:   http://127.0.0.1:8000/docs
#
# The API key is passed in when the container STARTS (--env-file), never copied
# into the image: anyone who gets the image must not get your key.

# Python 3.11: PyBullet ships ready-made Linux packages only up to 3.11 (same as CI).
FROM python:3.11-slim

# Print logs straight away, and don't write .pyc files into the image.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Only what the app needs to run: the project definition and the source code.
# Tests, evals results, .env and .venv are excluded by .dockerignore.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# Don't run as root: if the app were ever compromised, it can't change the system.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Docker (and cloud platforms) call /health to know the service is alive.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# 0.0.0.0 = accept connections from outside the container (127.0.0.1 would not).
CMD ["uvicorn", "armbench.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
