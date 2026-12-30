FROM node:24-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.14-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    BAGCOUNT_SETTINGS=config/render.yaml
COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt
COPY config/ config/
COPY detection/ detection/
COPY tracking/ tracking/
COPY counting/ counting/
COPY database/*.py database/
COPY backend/ backend/
COPY scripts/run_video.py scripts/
COPY models/bag_best.onnx models/
COPY --from=web /web/dist frontend/dist
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
