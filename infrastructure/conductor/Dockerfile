FROM oven/bun:1-alpine

# Compose is the generic deployment adapter; Docker Engine access stays on its internal socket.
RUN apk add --no-cache docker-cli docker-cli-compose
WORKDIR /opt/conductor
COPY package.json bun.lock ./
RUN bun install --frozen-lockfile --production
COPY contracts/ ./contracts/
COPY backplane/ ./backplane/
# contracts/jobs.ts imports ../../media/contracts/api.ts: it lands beside /opt/conductor, keeping that relative path valid. The `media` build context is
# the media service folder (Compose `build.additional_contexts: media: ../../../media`).
COPY --from=media contracts/ /opt/media/contracts/
# server/jobs/anatomy.ts imports ../../../anatomy/contracts/api.ts, beside /opt/conductor.
COPY --from=anatomy contracts/ /opt/anatomy/contracts/
# contracts/jobs.ts also imports ../../blender/contracts/api.ts, beside /opt/conductor.
COPY --from=blender contracts/ /opt/blender/contracts/
COPY server/ ./server/

ENV CONDUCTOR_DATA=/data CONDUCTOR_BIND=0.0.0.0 CONDUCTOR_PORT=8791 AISTUDIO_STACK_ROOT=/stack CONDUCTOR_POLICY=/config/policy.json
EXPOSE 8791
CMD ["bun", "run", "server/main.ts"]
