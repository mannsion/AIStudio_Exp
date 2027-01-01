# Watertight (research step 6). The research names WTiVo, whose native parts ship as Windows binaries with no source; its Python runner is published,
# so wtivo.cpp does what that runner asks of them: sparse OpenVDB fields, QEF proxy points, CGAL's parallel Delaunay, CelloCut's cell cut, a signed thin level set.
# It runs on the CPU, so no card's memory limits the grid. The cut uses Kolmogorov's maxflow, the solver CelloCut itself uses.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates g++ python3 python3-dev libopenvdb-dev libcgal-dev libtbb-dev libgmp-dev libmpfr-dev libboost-dev libboost-iostreams-dev libblosc-dev libimath-dev libeigen3-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
RUN uv venv --python /usr/bin/python3 /opt/venv && VIRTUAL_ENV=/opt/venv uv pip install numpy==2.5.4 trimesh==5.2.0 scipy==1.18.1 networkx==3.7 pillow==13.0.0 && rm -rf /tmp/uv-cache

ADD --checksum=sha256:159d6ecc2c8b891b38f65b4145113344511e4b26ccdebef332233f5b2b16176f https://github.com/gerddie/maxflow/archive/1e014806dc499143ba570341902ac13154dbd29c.tar.gz /tmp/maxflow.tar.gz
RUN mkdir -p /opt/maxflow && tar -xzf /tmp/maxflow.tar.gz -C /opt/maxflow --strip-components=1 && rm /tmp/maxflow.tar.gz

COPY common/engine_job.py watertight/run.py watertight/gear.py watertight/wtivo.cpp blender/tools/body.py /engine/
RUN cd /engine && g++ -std=c++17 -O3 -DNDEBUG -DCGAL_LINKED_WITH_TBB -DCGAL_CONCURRENT_TRIANGULATION_3 -I/usr/include/eigen3 -I/opt/maxflow wtivo.cpp \
    -o wtivo -lopenvdb -lImath-3_1 -ltbb -ltbbmalloc -lgmp -lmpfr -lblosc -lz -lpthread && rm wtivo.cpp && ./wtivo 2>&1 | grep -q usage

ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
