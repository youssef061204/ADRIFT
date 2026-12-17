FROM node:24-bookworm-slim AS web
WORKDIR /build
RUN npm install --global pnpm@10
COPY web/package.json web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY web/ .
RUN pnpm build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY app.py forecast.py search.py train.py evaluate.py data_pipeline.py protocol.json NOTICE ./
COPY adrift/ adrift/
COPY web/public/bundles web/public/bundles
COPY --from=web /build/dist web/dist
EXPOSE 8765
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8765"]
