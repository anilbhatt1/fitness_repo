# Fitness Buddy — single Cloud Run service (API + exported web bundle).
# Python 3.13 to match the dev venv. Run `expo export --output-dir backend/web` before deploy so
# the web/ folder is in the build context (see .dockerignore — web/ is NOT ignored).
FROM python:3.13-slim

WORKDIR /app

# Deps first for layer caching. psycopg[binary], cryptography, google-genai all ship manylinux
# wheels, so no build toolchain is needed on slim.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run injects $PORT (defaults to 8080). DATABASE_URL + LLM_* are set at deploy time.
ENV PORT=8080
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
