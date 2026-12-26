FROM node:24-bookworm-slim AS dashboard
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/src.tsx frontend/env.d.ts frontend/lessons.json frontend/tsconfig.json frontend/style.css frontend/vite.config.mjs ./
RUN ./node_modules/.bin/tsc --noEmit && ./node_modules/.bin/vite build

FROM python:3.12-slim
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --no-cache-dir -r requirements.txt
COPY quantvol quantvol
COPY --from=dashboard /ui/dist /work/frontend/dist
ENV PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=3).read()"]
CMD ["python","-m","uvicorn","quantvol.dashboard:app","--host","0.0.0.0"]