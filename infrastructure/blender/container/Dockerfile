# Headless Blender 5.2 LTS (official build) for the metric set renderer. Cycles CPU renders the depth, clay and outline passes; no GPU is reserved,
# so a set render never competes with an image or video generation for a card. The service itself runs on Blender's bundled Python
# (`blender-python`) and supervises BLENDER_WORKERS headless Blender processes.
FROM debian:trixie-slim

ARG BLENDER_ARCHIVE=blender-5.2.3-linux-x64.tar.xz
ARG BLENDER_SHA256=78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      curl ca-certificates xz-utils \
      libgl1 libglx-mesa0 libegl1 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libice6 libxkbcommon0 libxkbcommon-x11-0 libfontconfig1 libfreetype6 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# The official build bundles its own Python and numpy.
RUN curl -fsSL -o /tmp/blender.tar.xz "https://download.blender.org/release/Blender5.2/${BLENDER_ARCHIVE}" \
 && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/blender \
 && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
 && rm /tmp/blender.tar.xz \
 && ln -s /opt/blender/blender /usr/local/bin/blender \
 && ln -s "$(ls /opt/blender/*/python/bin/python3.[0-9]* | head -n 1)" /usr/local/bin/blender-python

RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin blender \
 && mkdir -p /work && chown blender:blender /work

WORKDIR /app
COPY server /app/server
COPY pipeline /app/pipeline
COPY contracts /app/contracts

USER blender
ENV BLENDER_BIND=0.0.0.0 \
    BLENDER_EXECUTABLE=/usr/local/bin/blender \
    BLENDER_PORT=8766 \
    BLENDER_ALLOWED_HOSTS=127.0.0.1,localhost,blender,traefik \
    HOME=/tmp \
    BLENDER_USER_CONFIG=/tmp/blender/config \
    BLENDER_USER_SCRIPTS=/tmp/blender/scripts \
    BLENDER_USER_DATAFILES=/tmp/blender/datafiles \
    BLENDER_USER_EXTENSIONS=/tmp/blender/extensions \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

EXPOSE 8766
HEALTHCHECK --interval=10s --timeout=5s --retries=3 CMD curl -fsS http://127.0.0.1:8766/health || exit 1

ENTRYPOINT ["blender-python", "-B", "/app/server/main.py"]
CMD ["--workspace", "/work", "--port", "8766", "--host", "0.0.0.0"]
