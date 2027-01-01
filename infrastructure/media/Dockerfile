# AIStudio media service: a small Bun server (server/) driving the FFmpeg CLI (lib/ffmpeg/). CPU-only, no GPU.
# FFmpeg 7.1 comes from Debian trixie's apt repository (libx264, libx265, SVT-AV1 enabled), not a static build:
# the distro package is signed and updates with the pinned base image, so there is no download checksum to maintain.
# The base is pinned by tag; pin its digest (docker buildx imagetools inspect debian:trixie-slim) when freezing a release.
FROM debian:trixie-slim

# fonts-dejavu-core is the font drawtext uses for contact sheet labels and titles (MEDIA_FONT below points the service at it).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core curl ca-certificates unzip \
 && rm -rf /var/lib/apt/lists/*

# Rhubarb Lip Sync 1.14.0 (the `lipsync` op): the release's Linux x86-64 build, with its `res/` beside the binary. GitHub lists
# no digest for this asset, so its sha256 was recorded from the download (87,225,003 bytes).
ARG RHUBARB_VERSION=1.14.0
ARG RHUBARB_SHA256=a9a9074862cff47b2d59b8bf399a678a3b0b74f9452ad6ad94cb292913dd8667
RUN curl -fsSL -o /tmp/rhubarb.zip "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v${RHUBARB_VERSION}/Rhubarb-Lip-Sync-${RHUBARB_VERSION}-Linux.zip" \
 && echo "${RHUBARB_SHA256}  /tmp/rhubarb.zip" | sha256sum -c - \
 && unzip -q /tmp/rhubarb.zip -d /opt \
 && mv "/opt/Rhubarb-Lip-Sync-${RHUBARB_VERSION}-Linux" /opt/rhubarb \
 && chmod -R a+rX /opt/rhubarb \
 && rm /tmp/rhubarb.zip
ENV PATH=/opt/rhubarb:${PATH}

COPY --from=oven/bun:1-debian /usr/local/bin/bun /usr/local/bin/bun

WORKDIR /opt/media
COPY package.json ./
COPY contracts/ ./contracts/
COPY lib/ ./lib/
COPY server/ ./server/

ENV SCRATCH_DIR=/scratch MEDIA_PORT=8791 MEDIA_BIND=0.0.0.0 MEDIA_FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
EXPOSE 8791
USER 1000:1000

CMD ["bun", "run", "server/main.ts"]
