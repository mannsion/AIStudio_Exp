# weightroom service: the Bun server (packages/) plus the built web UI (apps/web/dist).
# Stage 1 builds the web UI; stage 2 is the runtime with dependencies installed at build time.
FROM oven/bun:1-debian AS web
WORKDIR /src
COPY . .
RUN bun install && bun run web:build

FROM oven/bun:1-debian
WORKDIR /opt/weightroom
COPY package.json bun.lock ./
COPY packages/ ./packages/
COPY apps/web/package.json ./apps/web/package.json
COPY --from=web /src/apps/web/dist ./apps/web/dist
RUN bun install --frozen-lockfile --production && chmod -R a+rX /opt/weightroom

ENV WEIGHTROOM_HOME=/weightroom WEIGHTROOM_BIND=0.0.0.0 WEIGHTROOM_PORT=8793
EXPOSE 8793
CMD ["bun", "run", "packages/server/main.ts"]
