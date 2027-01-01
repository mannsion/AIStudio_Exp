# Compiled extensions for the character pipeline need nvcc, which only the
# matching devel image provides. Wheels and the mesh processor are copied
# into the runtime image below.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel@sha256:4e76657a91117d4373f0a4ba514fb55cbac4c846539aae8f36ed6800254c9a46 AS extensions

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates python3-venv && rm -rf /var/lib/apt/lists/*
RUN python -m venv --system-site-packages /opt/venv
# RTX 3090 Ti (8.6) and RTX 4090 (8.9); no GPU is visible while building.
ENV PATH="/opt/venv/bin:${PATH}" TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8
RUN python -m pip install --no-cache-dir ninja pybind11 setuptools wheel
WORKDIR /build
RUN git init hunyuan3d-wrapper && cd hunyuan3d-wrapper && git remote add origin https://github.com/kijai/ComfyUI-Hunyuan3DWrapper.git && git fetch --depth 1 origin 2609efa38f6a98292476f714839b7c1e5f9b699a && git checkout --detach FETCH_HEAD
RUN cd hunyuan3d-wrapper/hy3dgen/texgen/custom_rasterizer && python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .
RUN cd hunyuan3d-wrapper/hy3dgen/texgen/differentiable_renderer && python setup.py build_ext --inplace && mkdir -p /extensions && cp mesh_processor*.so /extensions/
# Hunyuan3D-2.1 Paint PBR's mesh inpaint processor (pybind11, no CUDA). Its custom_rasterizer kernel is the 2.0 wrapper's
# source (only licence headers and formatting differ, same `rasterize_image` binding), so the wheel above serves both packs.
RUN git init hunyuan3d-21 && cd hunyuan3d-21 && git remote add origin https://github.com/visualbruno/ComfyUI-Hunyuan3d-2-1.git && git fetch --depth 1 origin a0b26fbb94c9a9d32720526c52e64f87e05d2b53 && git checkout --detach FETCH_HEAD
RUN cd hunyuan3d-21/hy3dpaint/DifferentiableRenderer && python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .
# UniRig's point encoders need PyG scatter/cluster ops; no torch 2.14 wheels are published.
RUN python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels torch-scatter==2.1.2 torch-cluster==1.6.3
# UltraShape extracts its refined surface with cubvh's sparse marching cubes (CUDA, no wheels).
# Torch 2.14 headers need C++20; upstream only raises the standard for ROCm.
RUN git init cubvh && cd cubvh && git remote add origin https://github.com/ashawkey/cubvh.git && git fetch --depth 1 origin de1badf89b54975d407c42a02a47d41fa149e486 && git checkout --detach FETCH_HEAD && git submodule update --init --recursive --depth 1 && sed -i 's/^cpp_standard = 20 if IS_HIP_EXTENSION else 17$/cpp_standard = 20/' setup.py && grep -qx 'cpp_standard = 20' setup.py && python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .
# nvdiffrast 0.4.0 (NVlabs, the v0.4.0 tag's commit), the human pack's differentiable rasterizer: 0.4 compiles its CUDA extension
# at install time instead of JIT on first use, so the runtime image needs no nvcc. Only RasterizeCudaContext is used (no OpenGL).
RUN git init nvdiffrast && cd nvdiffrast && git remote add origin https://github.com/NVlabs/nvdiffrast.git && git fetch --depth 1 origin 253ac4fcea7de5f396371124af597e6cc957bfae && git checkout --detach FETCH_HEAD && python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .

FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates python3-venv libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
# The base image's unused build tool pins Click below Hugging Face's requirement.
RUN python -m pip uninstall --break-system-packages -y spin && python -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /opt/comfyui
# ComfyUI v0.49.0 (Ideogram 4.6, Ming-Image 0.2 Design & Layer, and SenseNova-U1.6 nodes; keep <= v0.49.0 while transformers is bundled).
RUN git init . && git remote add origin https://github.com/comfyanonymous/ComfyUI.git && git fetch --depth 1 origin 81ede5430d11d1b4020e8bf0d84fbf990896696e && git checkout --detach FETCH_HEAD && rm -rf .git

COPY constraints.txt /tmp/comfyui-constraints.txt
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r requirements.txt && python -m pip check

RUN git init /opt/corradapter && cd /opt/corradapter && git remote add origin https://github.com/SuhZhang/CorrAdapter.git && git fetch --depth 1 origin a269d224f89aa7ae2bed1b4c61b2613352e8a1d2 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init /opt/aistudio-plugins/aistudio-impact-pack && cd /opt/aistudio-plugins/aistudio-impact-pack && git remote add origin https://github.com/ltdrdata/ComfyUI-Impact-Pack.git && git fetch --depth 1 origin 429d0159ad429e64d2b3916e6e7be9c22d025c3c && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init /opt/aistudio-plugins/aistudio-impact-subpack && cd /opt/aistudio-plugins/aistudio-impact-subpack && git remote add origin https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git && git fetch --depth 1 origin 50c7b71a6a224734cc9b21963c6d1926816a97f1 && git checkout --detach FETCH_HEAD && rm -rf .git
COPY dependencies/requirements-character.txt /tmp/requirements-character.txt
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r /tmp/requirements-character.txt && python -m pip check
RUN git init /opt/aistudio-plugins/aistudio-ultimate-upscale && cd /opt/aistudio-plugins/aistudio-ultimate-upscale && git remote add origin https://github.com/ssitu/ComfyUI_UltimateSDUpscale.git && git fetch --depth 1 origin a5547db9e1d07d3318bb21e9e9c474f4c1e9c8df && git checkout --detach FETCH_HEAD && git submodule update --init --recursive --depth 1 && rm -rf .git
RUN git init /opt/aistudio-plugins/aistudio-detail-daemon && cd /opt/aistudio-plugins/aistudio-detail-daemon && git remote add origin https://github.com/Jonseed/ComfyUI-Detail-Daemon.git && git fetch --depth 1 origin 3394e44afea04ed0188fb37b21f0d9952469766b && git checkout --detach FETCH_HEAD && rm -rf .git
# Operator model paths are mounted from infrastructure/configuration by Compose at runtime.
COPY nodes/character_multiview /opt/aistudio-plugins/aistudio-character-multiview

# Hunyuan3D-2mv geometry and Hunyuan3D-2 paint: the pinned wrapper is loaded as
# a custom node pack, with its compiled rasterizer wheel and mesh processor.
# pymeshlab's filter and I/O plugins (face reduction) link against libOpenGL.
RUN apt-get update && apt-get install -y --no-install-recommends libopengl0 && rm -rf /var/lib/apt/lists/*
RUN git init /opt/aistudio-plugins/hunyuan3d-wrapper && cd /opt/aistudio-plugins/hunyuan3d-wrapper && git remote add origin https://github.com/kijai/ComfyUI-Hunyuan3DWrapper.git && git fetch --depth 1 origin 2609efa38f6a98292476f714839b7c1e5f9b699a && git checkout --detach FETCH_HEAD && rm -rf .git
COPY --from=extensions /wheels /tmp/wheels
COPY --from=extensions /extensions/ /opt/aistudio-plugins/hunyuan3d-wrapper/hy3dgen/texgen/differentiable_renderer/
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r /opt/aistudio-plugins/hunyuan3d-wrapper/requirements.txt /tmp/wheels/custom_rasterizer-*.whl && python -m pip check
# transformers 5 renamed DINOv2 weights; convert the 2mv checkpoint's legacy conditioner keys on load.
COPY patches/hunyuan3d-transformers5.patch /tmp/hunyuan3d-transformers5.patch
RUN cd /opt/aistudio-plugins/hunyuan3d-wrapper && git apply /tmp/hunyuan3d-transformers5.patch

# Hunyuan3D-2.1 Paint PBR (visualbruno's pack, nodes Hy3D21CameraConfig, Hy3DMultiViewsGenerator, Hy3DBakeMultiViews,
# Hy3DInPaint; workflow hunyuan21-paint): the mesh inpaint processor wheel from the builder, the 2.0 rasterizer wheel above,
# pytorch-lightning from the character requirements. The patch reads the paint pipeline and DINOv2-giant from Weightroom's
# read-only /models/diffusers (stage paint21) instead of Hub downloads, keeps its temporary and output files in ComfyUI's
# folders (the textured GLB numbered under output/ and listed under the `3d` history key, as SaveGLB does) and loads a mesh
# a job uploaded by its annotated name. Its prebuilt Windows/py3.11 wheels are removed.
RUN git init /opt/aistudio-plugins/aistudio-hunyuan3d21 && cd /opt/aistudio-plugins/aistudio-hunyuan3d21 && git remote add origin https://github.com/visualbruno/ComfyUI-Hunyuan3d-2-1.git && git fetch --depth 1 origin a0b26fbb94c9a9d32720526c52e64f87e05d2b53 && git checkout --detach FETCH_HEAD && rm -rf .git
COPY patches/hunyuan3d21-paint.patch /tmp/hunyuan3d21-paint.patch
RUN cd /opt/aistudio-plugins/aistudio-hunyuan3d21 && git apply /tmp/hunyuan3d21-paint.patch && rm -rf hy3dpaint/custom_rasterizer/dist hy3dpaint/DifferentiableRenderer/dist
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt /tmp/wheels/mesh_inpaint_processor-*.whl && python -m pip check && python -c "import mesh_inpaint_processor, pytorch_lightning, xatlas, pymeshlab, pygltflib"

# UniRig inference source stays outside the custom node path: its plugin entry
# point would build a separate pixi environment. nodes/unirig_character imports
# only its pinned inference package (SDPA attention, no Blender, no decimation).
RUN git init /opt/unirig && cd /opt/unirig && git remote add origin https://github.com/PozzettiAndrea/ComfyUI-UniRig.git && git fetch --depth 1 origin 69ee59dc459d2da7cb0291930c1f944886c31d7c && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt /tmp/wheels/torch_scatter-*.whl /tmp/wheels/torch_cluster-*.whl spconv-cu126==2.3.8 comfy-sparse-attn==0.0.9 einops addict timm scipy pygltflib && python -m pip check
ENV AISTUDIO_UNIRIG_SOURCE=/opt/unirig

# SkinTokens/TokenRig: stevelittlefish/ComfyUI-SkinTokens-NoBlender (MIT) vendors VAST-AI-Research/SkinTokens' torch core at
# 273b691d with Blender replaced by pure-Python glTF I/O. Its `skintokens` package stays outside the custom node path (its own
# loader downloads from the Hub); nodes/skintokens (baked below) imports it from AISTUDIO_SKINTOKENS_SOURCE and runs its pipeline.
# The offline patch resolves the checkpoints and the Qwen3 configuration from Weightroom's /models/skintokens (stage skintokens);
# the transfer patch bakes tangents (and a mirroring transform's winding) with the node transform it bakes positions with.
# Its requirements are met by the layers above plus lightning (the character requirements); open3d and flash-attn stay optional.
RUN git init /opt/skintokens && cd /opt/skintokens && git remote add origin https://github.com/stevelittlefish/ComfyUI-SkinTokens-NoBlender.git && git fetch --depth 1 origin 0f7cb09af87001333aa1127eb1df4a4b154487e7 && git checkout --detach FETCH_HEAD && rm -rf .git
COPY patches/skintokens-offline.patch patches/skintokens-transfer.patch /tmp/
RUN cd /opt/skintokens && git apply /tmp/skintokens-offline.patch /tmp/skintokens-transfer.patch && python -c "import lightning.pytorch, trimesh, pygltflib, scipy, einops, transformers, diffusers" && python -m pip check
ENV AISTUDIO_SKINTOKENS_SOURCE=/opt/skintokens
COPY nodes/skintokens /opt/aistudio-plugins/aistudio-skintokens

# UltraShape (nodes/ultrashape fork, bind-mounted): cubvh from the builder, OmegaConf for its configs.
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt /tmp/wheels/cubvh-*.whl omegaconf && python -m pip check && rm -rf /tmp/wheels

# Hi3D 1.0 (T8 pack): image-guided sparse-voxel refinement of a coarse mesh at 512, 1024 or 1536 (SDPA attention, no flash-attn).
# Weights come from Weightroom's read-only /models/Hi3D/v1.0 (stage "hi3d", extra-model-paths key `hi3d`); its download_missing stays off.
# Its other requirements (transformers, spconv-cu126, triton, trimesh, accelerate, safetensors) are already in the image; pyfqmr simplifies its output.
RUN git init /opt/aistudio-plugins/aistudio-hi3d && cd /opt/aistudio-plugins/aistudio-hi3d && git remote add origin https://github.com/T8mars/Comfyui-Hi3d-T8.git && git fetch --depth 1 origin 73848490976e6a9b0c735ce02984c03866a495e7 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt pyfqmr==0.4.0 && python -m pip check

# ControlNet preprocessing: comfyui_controlnet_aux supplies DWPose (TorchScript models, so no onnxruntime), Depth Anything V2
# and realistic lineart; the other preprocessors (and their mediapipe/trimesh/onnxruntime dependencies) are removed.
# Annotator checkpoints come from Weightroom's read-only /models/annotators view (stage "control"), never downloaded at run time.
# Its requirements are already met by the layers above (opencv, scipy, scikit-image, matplotlib, einops, pyyaml), so the
# import check stands in for a pip install. The hand and body modules import the deprecated scipy.ndimage.filters alias, which is switched to scipy.ndimage.
RUN git init /opt/aistudio-plugins/aistudio-controlnet-aux && cd /opt/aistudio-plugins/aistudio-controlnet-aux && git remote add origin https://github.com/Fannovel16/comfyui_controlnet_aux.git && git fetch --depth 1 origin 0cd290477128d42cdc3e76a826a402d866e8c684 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN cd /opt/aistudio-plugins/aistudio-controlnet-aux && find node_wrappers -maxdepth 1 -type f ! -name dwpose.py ! -name depth_anything_v2.py ! -name lineart.py -delete && sed -i 's/from scipy\.ndimage\.filters import/from scipy.ndimage import/' src/custom_controlnet_aux/dwpose/body.py src/custom_controlnet_aux/dwpose/hand.py && ! grep -rq 'ndimage\.filters' src/custom_controlnet_aux/dwpose src/custom_controlnet_aux/util.py
RUN python -c "import cv2, yaml, scipy.ndimage, skimage.measure, matplotlib, einops, huggingface_hub, PIL" && python -m pip check
ENV AUX_ANNOTATOR_CKPTS_PATH=/models/annotators
# Krea 2 control: facok's pack runs depth Control LoRAs (expanded input projection plus a VAE-encoded control latent);
# ostris's pack encodes the pose LoRA's control image as a Picture 1 reference (the pinned ComfyUI already feeds
# reference latents to Krea 2 with the index_timestep_zero method). Both are pure Python without requirements.
RUN git init /opt/aistudio-plugins/aistudio-krea2-control && cd /opt/aistudio-plugins/aistudio-krea2-control && git remote add origin https://github.com/facok/comfyui-krea2-controlnet.git && git fetch --depth 1 origin 79ebfd3bd80d2180b334dd7ce57f3c9ddaa0848f && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init /opt/aistudio-plugins/aistudio-krea2-ostris-edit && cd /opt/aistudio-plugins/aistudio-krea2-ostris-edit && git remote add origin https://github.com/ostris/comfyui-krea2-ostris-edit.git && git fetch --depth 1 origin 7756566160c4a1b24bb1bd9f0ff3ced1a83d7547 && git checkout --detach FETCH_HEAD && rm -rf .git
# Adhit's standalone pose runtime uses its own sampler and a full-precision Turbo checkpoint.
RUN git init /opt/aistudio-plugins/aistudio-krea2-pose && cd /opt/aistudio-plugins/aistudio-krea2-pose && git remote add origin https://github.com/s-adhit/ComfyUI-Krea2-Pose.git && git fetch --depth 1 origin 31ad2cb548120237481f28d6609390e619bfc354 && git checkout --detach FETCH_HEAD && rm -rf .git
COPY nodes/krea2_pose/runtime.patch /tmp/krea2-pose-runtime.patch
RUN cd /opt/aistudio-plugins/aistudio-krea2-pose && git apply /tmp/krea2-pose-runtime.patch
RUN python -c "import diffusers, transformers, safetensors, huggingface_hub, einops, PIL, numpy; from diffusers import AutoencoderKLQwenImage; from transformers import Qwen3VLForConditionalGeneration" && python -m pip check
COPY nodes/aistudio_control /opt/aistudio-plugins/aistudio-control
# MiniMax H3 memory patches (KJNodes): MiniMaxChunkFeedForward splits the MLP by tokens and MiniMaxLowVRAMAttention the
# attention call by head groups; both are exact (rows and heads are independent; each chunk still runs the fused INT8 kernel
# and ComfyUI's attention backend), so a 15 s clip's activations leave more of the DiT on the card instead of offloaded.
RUN git init /opt/aistudio-plugins/aistudio-kjnodes && cd /opt/aistudio-plugins/aistudio-kjnodes && git remote add origin https://github.com/kijai/ComfyUI-KJNodes.git && git fetch --depth 1 origin d7641533d6634eb05f8570c980fce8fc8528dc7b && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r /opt/aistudio-plugins/aistudio-kjnodes/requirements.txt && python -m pip check

# H3 packs, each pinned to the HEAD of its repository on 2026-10-19 (git ls-remote): the latent relay that carries a take's latent into the
# next take, Veda learned sparse attention (its predictors come from the models manifest), AudioRefine (audio-only re-render), FaceRefine
# (small faces in wide shots), the LBH latent upscaler fork, and the GGUF loader (leejet's fork reads qwen_image21 GGUF files). Their
# requirements install under the same constraints file, and each step checks the environment.
RUN git init /opt/aistudio-plugins/aistudio-h3-latent-relay && cd /opt/aistudio-plugins/aistudio-h3-latent-relay && git remote add origin https://github.com/ZenHG/ComfyUI-H3-Latent-Relay.git && git fetch --depth 1 origin 4c41b1828592fd6f76e90ceee55d876eb2f62893 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r /opt/aistudio-plugins/aistudio-h3-latent-relay/requirements.txt && python -m pip check
RUN git init /opt/aistudio-plugins/aistudio-veda-sparse && cd /opt/aistudio-plugins/aistudio-veda-sparse && git remote add origin https://github.com/veda-sparse/Veda-on-ComfyUI.git && git fetch --depth 1 origin 67e4eb5541b648555563144401ebaba832bd73ec && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r /opt/aistudio-plugins/aistudio-veda-sparse/requirements.txt && python -m pip check
RUN git init /opt/aistudio-plugins/aistudio-h3-audiorefine && cd /opt/aistudio-plugins/aistudio-h3-audiorefine && git remote add origin https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine.git && git fetch --depth 1 origin d78d34f2f1100b0422047e9d784a3bdb4e1061d3 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip check
RUN git init /opt/aistudio-plugins/aistudio-h3-facerefine && cd /opt/aistudio-plugins/aistudio-h3-facerefine && git remote add origin https://github.com/Carasibana/ComfyUI-H3-FaceRefine.git && git fetch --depth 1 origin d8521d14fe0d721d80cd9417fff5a559cbc21aba && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r /opt/aistudio-plugins/aistudio-h3-facerefine/requirements.txt && python -m pip check
# NativeAudioLock (SveSop): encodes a finished take's picture and sound back into one H3 AV latent (the audio-refine, face-refine and
# refine workflows start from a take's mp4); pure Python over torch and torchaudio, pinned at HEAD on 2026-10-19.
RUN git init /opt/aistudio-plugins/aistudio-h3-audiolock && cd /opt/aistudio-plugins/aistudio-h3-audiolock && git remote add origin https://github.com/SveSop/ComfyUI-H3-NativeAudioLock.git && git fetch --depth 1 origin 699e58e51b1c8e12b8c0f0dd55da603d870d20e6 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -c "import torchaudio" && python -m pip check
# Larryvrh's MiniMax-H3 Turbo pack, pinned at HEAD on 2026-10-21: MiniMaxH3TurboLoRA (bypass adapter, sharp on INT8 ConvRot bases) and MiniMaxH3TurboSampler (dual audio/video clock); no requirements beyond ComfyUI.
RUN git init /opt/aistudio-plugins/aistudio-h3-turbo && cd /opt/aistudio-plugins/aistudio-h3-turbo && git remote add origin https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo.git && git fetch --depth 1 origin 4274783a23afcfdbea3b4876cb79effd6c510785 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init /opt/aistudio-plugins/aistudio-h3-latent-upscaler && cd /opt/aistudio-plugins/aistudio-h3-latent-upscaler && git remote add origin https://github.com/xmarre/Comfyui_Minimax_h3_latent_Upscaler-Plus.git && git fetch --depth 1 origin 1ddcc33e9b674aaabbccc3808fe36e1a47bdd36d && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt einops && python -m pip check
RUN git init /opt/aistudio-plugins/aistudio-gguf && cd /opt/aistudio-plugins/aistudio-gguf && git remote add origin https://github.com/leejet/ComfyUI-GGUF.git && git fetch --depth 1 origin 373048b8403a7820620065210a691263d4da0a61 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt "gguf>=0.13.0" && python -m pip check
# Frame interpolation (RIFE) and FlashVSR v1.1 video super-resolution, each pinned to its default branch's HEAD. Everything in the RIFE
# pack's requirements-no-cupy.txt is already in the image except opencv-contrib-python, which is left out on purpose: the image carries
# opencv-python (ultralytics) and a second cv2 distribution would overwrite it, and the RIFE node never imports cv2. Its install.py is
# never run, since it pip-installs cupy through os.system. config.yaml points its checkpoints at /models/frame_interpolation: /models is
# the Weightroom view, which ComfyUI reads as its models folder (--models-directory in the CUDA override). FlashVSR loads FlashVSR-v1.1/
# from that same folder. Its requirements are met by the layers above too, so import checks stand in for pip installs (no sageattention,
# flash-attn or block-sparse-attn; its sparse attention runs the pack's own Triton kernel, and the image has gcc for Triton's launchers).
RUN git init /opt/aistudio-plugins/aistudio-frame-interpolation && cd /opt/aistudio-plugins/aistudio-frame-interpolation && git remote add origin https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git && git fetch --depth 1 origin 26545cc2dd95bc3d27f056016300673bdeee78f5 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN cd /opt/aistudio-plugins/aistudio-frame-interpolation && sed -i 's|^ckpts_path: .*$|ckpts_path: "/models/frame_interpolation"|' config.yaml && grep -qx 'ckpts_path: "/models/frame_interpolation"' config.yaml
RUN python -c "import yaml, einops, kornia, scipy, cv2, torchvision" && python -m pip check
RUN git init /opt/aistudio-plugins/aistudio-flashvsr && cd /opt/aistudio-plugins/aistudio-flashvsr && git remote add origin https://github.com/lihaoyun6/ComfyUI-FlashVSR_Ultra_Fast.git && git fetch --depth 1 origin 4820b3f02347bddcbbb9a5a85ab7638fe976366e && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -c "import torch, torchvision, triton, numpy, einops, safetensors, tqdm, PIL, huggingface_hub" && python -m pip check
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r manager_requirements.txt && python -m pip check

# Qwen3-TTS (Sound plugin): runs on BOTH comfyui and comfyui-video containers on whichever GPU is free in Conductor's queue.
# Uses its own isolated venv (/opt/qwen3tts-venv) inheriting base system PyTorch+CUDA, pinned to Qwen3-TTS's exact upstream
# transformers==4.57.3 + accelerate==1.12.0 + qwen-tts==0.1.1 so it never conflicts with ComfyUI's transformers 5.x venv.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg sox && rm -rf /var/lib/apt/lists/*
RUN /usr/bin/python3 -m venv --system-site-packages /opt/qwen3tts-venv && \
    /opt/qwen3tts-venv/bin/python -m pip install --no-cache-dir \
      transformers==4.57.3 accelerate==1.12.0 soundfile librosa sox onnxruntime einops && \
    /opt/qwen3tts-venv/bin/python -m pip install --no-cache-dir --no-deps qwen-tts==0.1.1 && \
    /opt/qwen3tts-venv/bin/python -c "import torch, transformers, qwen_tts, soundfile, librosa, sox; from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer; from qwen_tts.core.models import Qwen3TTSConfig; c = Qwen3TTSConfig().talker_config; assert hasattr(c, 'pad_token_id'); print('qwen3tts venv ok:', torch.__version__, transformers.__version__)"
# Kandinsky ImageSR 2.0 (diffusion super-resolution x1/x2/x4 with ConvRot INT8 support): library + ComfyUI custom node pack.
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt loguru && \
    git init /tmp/kandinsky-image-sr && cd /tmp/kandinsky-image-sr && \
    git remote add origin https://github.com/kandinskylab/kandinsky-image-sr.git && \
    git fetch --depth 1 origin 908daa1a26cf942b1ecb06a0b02cab5776e39bb6 && git checkout --detach FETCH_HEAD && \
    sed -i 's/"transformers>=5.20,<6"/"transformers>=5.18,<6"/' pyproject.toml && \
    grep -q '"transformers>=5.18,<6"' pyproject.toml && \
    python -m pip install --no-cache-dir --no-deps . && \
    mkdir -p /opt/aistudio-plugins/aistudio-kandinsky-imagesr && \
    cp -r /tmp/kandinsky-image-sr/comfyui/. /opt/aistudio-plugins/aistudio-kandinsky-imagesr/ && \
    cd /opt/comfyui && rm -rf /tmp/kandinsky-image-sr && \
    python -c "import torch; from kandinsky_image_sr import KandinskyImageSRPipeline" && python -m pip check

COPY nodes/aistudio_qwen3tts /opt/aistudio-plugins/aistudio-qwen3tts

EXPOSE 8188
CMD ["python", "main.py", "--listen", "0.0.0.0", "--enable-manager"]
