FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl bzip2 libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/download_models.sh scripts/
RUN ./scripts/download_models.sh
COPY agent agent
COPY client client
COPY bench bench
COPY tests tests
ENV PYTHONPATH=/app RTMM_HOST=0.0.0.0 RTMM_PORT=8765
EXPOSE 8765
HEALTHCHECK CMD curl -fs localhost:8765/health || exit 1
CMD ["python", "-m", "agent.server"]
