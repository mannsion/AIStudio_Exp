FROM oven/bun:1-debian AS build

WORKDIR /stack/apps/desktop
COPY apps/desktop/package.json apps/desktop/bun.lock ./
RUN bun install --frozen-lockfile

WORKDIR /stack
COPY apps/desktop/tsconfig.json apps/desktop/vite.config.ts ./apps/desktop/
COPY apps/desktop/src/ ./apps/desktop/src/
COPY apps/desktop/public/ ./apps/desktop/public/
COPY apps/desktop/defaultSettings/ ./apps/desktop/defaultSettings/
COPY infrastructure/configuration/ ./infrastructure/configuration/
COPY infrastructure/conductor/contracts/ ./infrastructure/conductor/contracts/
COPY infrastructure/conductor/backplane/ ./infrastructure/conductor/backplane/
COPY infrastructure/conductor/server/types.ts ./infrastructure/conductor/server/types.ts
COPY infrastructure/conductor/server/control/types.ts ./infrastructure/conductor/server/control/types.ts
COPY infrastructure/media/contracts/ ./infrastructure/media/contracts/
COPY infrastructure/browser/server/types.ts ./infrastructure/browser/server/types.ts
COPY infrastructure/weightroom/packages/ ./infrastructure/weightroom/packages/
WORKDIR /stack/apps/desktop
RUN bun run build

FROM oven/bun:1-debian
ENV NITRO_HOST=0.0.0.0 NITRO_PORT=3100 AISTUDIO_STACK_ROOT=/stack
COPY --from=build /stack/apps/desktop/.output/ /opt/aistudio/
COPY --from=build /stack/apps/desktop/defaultSettings/ /opt/aistudio/defaultSettings/
WORKDIR /stack/apps/desktop
EXPOSE 3100
CMD ["bun", "run", "/opt/aistudio/server/index.mjs"]
