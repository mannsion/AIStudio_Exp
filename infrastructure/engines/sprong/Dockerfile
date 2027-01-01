# SprongMotion-14M (research step 13, Bit's fast look): the plain-C runtime of release v1.1.0, built here, driven through ctypes on
# the CPU. No card, no network: the 33 MB GGUF comes from the model view. numpy and scipy only do the retargeting.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends build-essential git ca-certificates python3 python3-venv && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/sprongmotion
RUN git init . && git remote add origin https://github.com/SegerEnd/sprongmotion-runtime.git && git fetch --depth 1 origin e11fe9ae04cefdf964345670eea0427e4d0049a3 && git checkout --detach FETCH_HEAD && rm -rf .git
# the library's own warning flags minus -Werror (newer compilers than its CI add warnings); -ffp-contract=off keeps its bit-exact maths
RUN make lib WFLAGS="-std=c11 -ffp-contract=off -Iinclude" && test -f build/libsprongmotion.so

RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3

COPY common/engine_job.py sprong/run.py sprong/retarget.py /engine/
ENV PYTHONPATH=/engine PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
