# Container for hosting the web app online (Hugging Face Spaces, Render, Railway, Fly.io, any Docker host).
# Build:  docker build -t steam-recs .
# Run:    docker run -p 8000:8000 steam-recs        -> http://localhost:8000
# The image includes webapp/artifacts (the real model) if present, otherwise the demo artifacts.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app

COPY webapp/requirements.txt webapp/requirements.txt
RUN pip install --no-cache-dir -r webapp/requirements.txt

COPY webapp/ webapp/

# run as a non-root user (required by Hugging Face Spaces, good practice elsewhere)
RUN useradd -m appuser && chown -R appuser /app
USER appuser

WORKDIR /app/webapp
EXPOSE 8000
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
