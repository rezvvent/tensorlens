FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY packages/ ./packages/
COPY server/ ./server/
RUN pip install --no-cache-dir '.[server]' && useradd --system --uid 10001 tensorlens && mkdir /data && chown tensorlens /data
COPY --from=ui /ui/dist /ui
ENV TENSORLENS_DB=/data/tensorlens.db TENSORLENS_WEB_DIR=/ui
USER tensorlens
EXPOSE 8765
CMD ["tensorlens", "serve", "--host", "0.0.0.0"]
