# React build: Compose uses ./frontend as this target's build context.
# Other targets keep the original repository-root build context.
FROM node:22-alpine AS frontend-build
WORKDIR /ui
COPY package*.json ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY . .
RUN npm run build

# One-shot publisher. No HTTP server, no exposed port, no ML runtime.
FROM alpine:3.22 AS frontend
COPY --from=frontend-build /ui/dist /dist
COPY publish.sh /usr/local/bin/publish-frontend
ENTRYPOINT ["/bin/sh", "/usr/local/bin/publish-frontend"]

FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY . .

FROM runtime AS airflow
RUN pip install apache-airflow==2.10.5
ENV AIRFLOW_HOME=/airflow AIRFLOW__CORE__LOAD_EXAMPLES=false AIRFLOW__CORE__EXECUTOR=SequentialExecutor
RUN mkdir -p /airflow
