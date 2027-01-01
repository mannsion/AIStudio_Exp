# Blender as a one-shot engine: every mesh step the research does in Blender runs here (p.25, p.39). The sheet Bit looks at and the page's light
# copy, CurioMesh with its Turbo core, QuadWild-BiMDF, seams and packing, weights, bake and export. It runs on the CPU unless the job holds a card.
FROM scratch AS claire_source
# NVIDIA Maya-ACE Claire sample geometry, MIT: https://github.com/NVIDIA/Maya-ACE/blob/release/2.0/LICENSE.txt
ADD --checksum=sha256:6320bc3c07b8ab981a0f7deda3a555cc9347bfc56e1ac7461133a55a3b5046c0 https://media.githubusercontent.com/media/NVIDIA/Maya-ACE/refs/heads/release/2.0/sample_project/maya_geom/claire_geom_v3.ma /claire_geom_v3.ma
ADD --checksum=sha256:1b5d1c68f3e42a5a880eb0d6ef1ca6f7479bbf94475234f2caf52efb347cdd55 https://raw.githubusercontent.com/NVIDIA/Maya-ACE/release/2.0/LICENSE.txt /LICENSE.txt

FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl unzip xz-utils python3 python3-venv python3-pil python3-numpy python3-scipy \
    libgl1 libegl1 libglib2.0-0 libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libxkbcommon0 libgomp1 libopenblas0 libgmpxx4ldbl libgfortran5 \
  && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec https://download.blender.org/release/Blender5.2/blender-5.2.3-linux-x64.tar.xz /tmp/blender.tar.xz
RUN mkdir -p /opt/blender && tar --extract --xz --file /tmp/blender.tar.xz --directory /opt/blender --strip-components=1 && rm /tmp/blender.tar.xz
ENV PATH="/opt/blender:${PATH}"

# meshoptimizer's gltfpack: the page's light copy
ADD --checksum=sha256:0666d9dc40d60fe5b9a45f3fc24f8e6ca87112974bd5de9ca57152aa13d06017 https://github.com/zeux/meshoptimizer/releases/download/v1.3/gltfpack-ubuntu.zip /tmp/gltfpack.zip
RUN unzip -q /tmp/gltfpack.zip -d /usr/local/bin && chmod +x /usr/local/bin/gltfpack && rm /tmp/gltfpack.zip

# CurioMesh 0.9.6 with its compiled Turbo core, unpacked where its runner looks for a repository (its module name must be a valid identifier)
ADD --checksum=sha256:3a6ad34d3ed6463b21dde56ac3a5f8f1656aac60fe11a328cec430201d6f86e2 https://github.com/CurioCrafter/CurioMesh/releases/download/v0.9.6/curiomesh-0.9.6-blender-5.2-extension.zip /tmp/curiomesh.zip
ADD --checksum=sha256:c671ef253342422b54759aafe6b48e70f8f6c7653783ae80ca23d84fecc79aa1 https://github.com/CurioCrafter/CurioMesh/releases/download/v0.9.6/curiomesh-0.9.6-agent-skills.zip /tmp/curiomesh-skills.zip
RUN mkdir -p /opt/curiomesh/curiomesh /opt/curiomesh/skills && unzip -q /tmp/curiomesh.zip -d /opt/curiomesh/curiomesh && unzip -q /tmp/curiomesh-skills.zip -d /opt/curiomesh/skills && rm /tmp/curiomesh.zip /tmp/curiomesh-skills.zip

# QuadWild-BiMDF's release: flowing quads, told which lines to follow
ADD --checksum=sha256:f27d9f2ffebf4eafca4ca0ce45b21e5c6cc6fbee70dd8573f5e6dd7cd6b7ccc1 https://github.com/cgg-bern/quadwild-bimdf/releases/download/v0.0.2/linux-binaries.zip /tmp/quadwild.zip
RUN mkdir -p /opt/quadwild && unzip -q /tmp/quadwild.zip -d /opt/quadwild && rm /tmp/quadwild.zip && find /opt/quadwild -maxdepth 3 -type f \( -name quadwild -o -name quad_from_patches \) -exec chmod +x {} +

# MediaPipe's face landmarks: the guide rings around the eyes and mouth (its CPU build, no card)
RUN python3 -m venv --system-site-packages /opt/venv && /opt/venv/bin/pip install --no-cache-dir mediapipe==0.10.21
ADD --checksum=sha256:64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task /opt/mediapipe/face_landmarker.task
RUN chmod a+r /opt/mediapipe/face_landmarker.task

# MPFB's pinned GPL addon and its bundled CC0 basemesh, targets and rig assets.
ADD --checksum=sha256:aef0a8860e1a0bf0dac68a61ab5384f8a466cafdfd8ab1dcf9de904b77cd33cd https://github.com/makehumancommunity/mpfb2/archive/6ff1eb358f6c1959ced77e79e6dd2406d9a71f49.tar.gz /tmp/mpfb.tar.gz
RUN mkdir -p /opt/mpfb && tar -xzf /tmp/mpfb.tar.gz --strip-components=2 -C /opt/mpfb mpfb2-6ff1eb358f6c1959ced77e79e6dd2406d9a71f49/src/mpfb && rm /tmp/mpfb.tar.gz

# Official MPFB skin used by the native-material workflow.
ADD --checksum=sha256:bcb9c2c8ace23880bc4407602a249abbcf4608b6ba0894e423b031913012a363 https://download.tuxfamily.org/makehuman/assets/1.2/base/skins/textures/middleage_lightskinned_female_diffuse.png /opt/mpfb-assets/skin.png
RUN chmod a+r /opt/mpfb-assets/skin.png

# Official CC0 ARKit face-unit targets. MPFB's system-target lookup scans gzip files.
ADD --checksum=sha256:d113107bd7eb59f3af4df6fc0ec29bfcc593f496d0b336aec14f086a80ce7146 https://files2.makehumancommunity.org/functional/faceunits01.zip /tmp/mpfb-faceunits.zip
RUN unzip -q /tmp/mpfb-faceunits.zip 'targets/faceunits/*.target' -d /opt/mpfb/mpfb/data && find /opt/mpfb/mpfb/data/targets/faceunits -type f -name '*.target' -exec gzip -n {} + && test "$(find /opt/mpfb/mpfb/data/targets/faceunits -type f -name '*.target.gz' | wc -l)" -eq 52 && chmod -R a+rX /opt/mpfb/mpfb/data/targets/faceunits && rm /tmp/mpfb-faceunits.zip

# Official CC0 system assets: keep only the native eyes, teeth, tongue and eye material.
ADD --checksum=sha256:b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107 https://files2.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip /tmp/mpfb-system.zip
RUN unzip -q /tmp/mpfb-system.zip 'eyes/high-poly/*' 'eyes/materials/brown.mhmat' 'eyes/materials/brown_eye.png' 'teeth/teeth_base/*' 'tongue/tongue01/*' -x '*.thumb' -d /opt/mpfb-assets/native-face && chmod -R a+rX /opt/mpfb-assets/native-face && rm /tmp/mpfb-system.zip

# CurioMesh's own wrapper of the QuadWild programs, kept beside its fit (the release leaves it out because it needs the programs)
COPY blender/flowtool.py /engine/flowtool.py
COPY common/engine_job.py common/view_cameras.py common/soma.py common/cycles_device.py common/palm_mapping.py common/gltf_import.py common/shoulder_recipe.py common/secondary.py blender/run.py /engine/
COPY blender/tools /engine/tools
COPY --from=claire_source /LICENSE.txt /opt/mpfb-assets/native-face/claire-LICENSE.txt
RUN --mount=type=bind,from=claire_source,source=/claire_geom_v3.ma,target=/tmp/claire_geom_v3.ma /opt/venv/bin/python /engine/tools/anatomy/face/claire_topology.py /tmp/claire_geom_v3.ma /opt/mpfb-assets/native-face/claire-mouth.npz && chmod a+r /opt/mpfb-assets/native-face/claire-mouth.npz /opt/mpfb-assets/native-face/claire-LICENSE.txt
COPY rig/poses.py /engine/tools/anatomy/poses.py
ENV PYTHONPATH=/engine:/opt/curiomesh/curiomesh
ENV CURIOMESH_REPO=/opt/curiomesh/curiomesh
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
