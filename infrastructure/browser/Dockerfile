# AIStudio browser service: headless Chromium (from Microsoft's pinned Playwright image) driven
# by a small Bun server (server/). Pinned by digest, like the other services' base images.
FROM mcr.microsoft.com/playwright:v1.63.0-noble@sha256:bc6ab0d6d44ff4826e4cb8c1e6d801e185bfc42bb0753f8e2a30efc70db054c7

COPY --from=oven/bun:1-debian /usr/local/bin/bun /usr/local/bin/bun

WORKDIR /opt/browser
COPY package.json bun.lock ./
# Install playwright-core at build time; Chromium itself comes from the base image.
RUN bun install --frozen-lockfile --production && chmod -R a+rX /opt/browser/node_modules
COPY server/ ./server/

ENV BROWSER_DATA=/data BROWSER_PORT=8792 BROWSER_BIND=0.0.0.0 BROWSER_POLICY=/config/policy.json
EXPOSE 8792
USER pwuser

CMD ["bun", "run", "server/main.ts"]
