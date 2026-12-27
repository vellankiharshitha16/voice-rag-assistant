# ==============================================================================
# Stage 1: Build static React + TypeScript bundle
# ==============================================================================
FROM node:22-alpine AS builder

WORKDIR /app

ARG VITE_API_URL=
ARG VITE_WS_URL=
ARG VITE_ACCESS_KEY=
ENV VITE_API_URL=${VITE_API_URL}
ENV VITE_WS_URL=${VITE_WS_URL}
ENV VITE_ACCESS_KEY=${VITE_ACCESS_KEY}

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build

# ==============================================================================
# Stage 2: Serve static assets + reverse-proxy API/WebSocket via Nginx
# ==============================================================================
FROM nginx:1.27-alpine AS runtime

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1/ >/dev/null || exit 1
