/**
 * Families: the architecture-lineage tree (data; see docs/compatibility.md §3).
 *
 * Evidence sources and where their exact strings were checked:
 * - `civitaiBaseModel`: Civitai's live `baseModel` enum, sampled from
 *   `GET /api/v1/models` (Most Downloaded, 600 models) plus `types=` queries
 *   for Checkpoint/LORA/LoCon/DoRA/Controlnet/VAE/… (2026-10-05, public, no key).
 * - `hfBaseModel` / `hfTags`: `GET huggingface.co/api/models/<repo>` for each listed repo
 *   (2026-10-05, public, no key) — the repo id itself is what a fine-tune's
 *   `base_model` front-matter points at.
 * - `pathHints`: the real file tree under `/data/aimodels` (headers only; see
 *   packages/formats/tests/fixtures and tests/tools/gen-fixtures.ts).
 * - `ggufArchitecture`: `general.architecture` read from a real GGUF header
 *   (`unet/wan22…Q8H.gguf` → `"wan"`); `qwen3`/`qwen3moe` are llama.cpp's documented
 *   architecture ids, not locally fixture-verified (no qwen3 GGUF lives under
 *   `/data/aimodels` — Strata's packed shards are a different, non-llama.cpp-standard
 *   layout and are out of this package's fixture scope).
 *
 * Deviation from the illustrative list in the task brief: **`krea2` is not an `sdxl`
 * child.** Every local `checkpoints/sdxl/krea2/*.safetensors` file (and
 * `checkpoints/flux1.d/getphatKrea2RealityHardcoreV5.safetensors`, misfiled by the
 * user under `flux1.d`) has `__metadata__.ss_base_model_version: "krea2"` and a tensor
 * signature (`model.diffusion_model.blocks.N.attn.wq/wk/wv/wo`, `txtfusion.*`,
 * `qknorm`) that is neither SDXL's UNet nor Flux's `double_blocks`/`single_blocks`.
 * Civitai's own `baseModel` enum agrees: `"Krea 2"` is a sibling of `"SDXL 1.0"` and
 * `"Flux.1 D"`, not a variant of either. `krea2` is therefore its own top-level family;
 * the user's `sdxl/krea2` folder is just their own filing choice, not evidence of
 * lineage. `pathHints` still covers the literal folder name per the brief.
 */

import type { Claim, Family } from './types.ts'

export const FAMILIES: Family[] = [
  // --- Stable Diffusion / SDXL lineage ---------------------------------------------------------
  {
    id: 'sd15',
    label: 'Stable Diffusion 1.5',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['SD 1.4', 'SD 1.5', 'SD 1.5 LCM', 'SD 1.5 Hyper', 'SD 2.0', 'SD 2.1', 'SD 2.1 768'],
      hfBaseModel: ['runwayml/stable-diffusion-v1-5', 'stable-diffusion-v1-5/stable-diffusion-v1-5'],
      pathHints: ['sd15', 'sd-1.5', 'sd_1.5'],
    },
  },
  {
    id: 'sdxl',
    label: 'SDXL',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['SDXL 0.9', 'SDXL 1.0', 'SDXL 1.0 LCM', 'SDXL Hyper', 'SDXL Lightning', 'SDXL Turbo', 'SDXL Distilled'],
      hfBaseModel: ['stabilityai/stable-diffusion-xl-base-1.0'],
      pathHints: ['sdxl'],
    },
  },
  {
    id: 'illustrious',
    label: 'Illustrious XL',
    parent: 'sdxl',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Illustrious'],
      hfBaseModel: ['OnomaAIResearch/Illustrious-XL-v1.0', 'OnomaAIResearch/Illustrious-xl-early-release-v0'],
      pathHints: ['illustrious'],
    },
  },
  {
    id: 'noobai',
    label: 'NoobAI XL',
    parent: 'illustrious',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['NoobAI'],
      hfBaseModel: ['Laxhar/noobai-XL-1.1', 'Laxhar/noobai-XL-1.0', 'Laxhar/noobai-XL-Vpred-1.0'],
      pathHints: ['noobai', 'noob-'],
    },
  },
  // --- AuraFlow and Pony V7 (its fine-tune; an AuraFlow DiT, not SDXL). Listed before `pony`: claims are read in this
  // order, so a file name that carries both hints resolves to Pony V7 when the two weigh the same ------------------
  {
    id: 'auraflow',
    label: 'AuraFlow',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['AuraFlow'],
      hfBaseModel: ['fal/AuraFlow'], // fal's AuraFlow repository (the model the Pony V7 card names as its architecture)
      pathHints: ['auraflow', 'aura_flow'],
    },
  },
  {
    id: 'pony-v7',
    label: 'Pony V7',
    parent: 'auraflow',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Pony V7'], // the exact Civitai `baseModel` string (checked 2026-10-19)
      hfBaseModel: ['purplesmartai/pony-v7-base'],
      pathHints: ['pony-v7', 'pony_v7', 'ponyv7'],
    },
  },
  {
    id: 'pony',
    label: 'Pony Diffusion',
    parent: 'sdxl',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Pony'],
      pathHints: ['pony'],
    },
  },
  // --- bigASP (a large SDXL fine-tune line; v2.0 is filed as `SDXL 1.0`, v2.5 as `Other`, so its model id is curated in
  // MODEL_FAMILY_OVERRIDES at the end of this file) ------------------------------------------------------------------
  {
    id: 'bigasp',
    label: 'bigASP',
    parent: 'sdxl',
    modality: 'image',
    aliases: {
      pathHints: ['bigasp', 'big-asp'],
    },
  },
  // --- Krea 2 (its own architecture — see module note above) -----------------------------------
  {
    id: 'krea2',
    label: 'Krea 2',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Krea 2', 'Krea 2 Turbo'],
      hfBaseModel: ['Comfy-Org/Krea-2'],
      pathHints: ['krea2', 'krea-2', 'krea_2'],
    },
  },
  // --- Flux.1 lineage ---------------------------------------------------------------------------
  {
    id: 'flux1',
    label: 'Flux.1',
    modality: 'image',
    aliases: {
      pathHints: ['flux1', 'flux'],
    },
  },
  {
    id: 'flux1-dev',
    label: 'Flux.1 [dev]',
    parent: 'flux1',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Flux.1 D'],
      hfBaseModel: ['black-forest-labs/FLUX.1-dev'],
      pathHints: ['flux1.d', 'flux1-dev', 'flux-dev'],
    },
  },
  {
    id: 'flux1-schnell',
    label: 'Flux.1 [schnell]',
    parent: 'flux1',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Flux.1 S'],
      hfBaseModel: ['black-forest-labs/FLUX.1-schnell'],
      pathHints: ['flux1-schnell', 'flux-schnell', 'schnell'],
    },
  },
  {
    id: 'flux1-kontext',
    label: 'Flux.1 Kontext',
    parent: 'flux1',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Flux.1 Kontext'],
      hfBaseModel: ['black-forest-labs/FLUX.1-Kontext-dev'],
      pathHints: ['flux1-kontext', 'flux-kontext', 'kontext'],
    },
  },
  {
    id: 'flux1-krea',
    label: 'Flux.1 Krea',
    parent: 'flux1',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Flux.1 Krea'],
      hfBaseModel: ['black-forest-labs/FLUX.1-Krea-dev'],
      pathHints: ['flux1-krea', 'flux-krea'],
    },
  },
  {
    id: 'chroma',
    label: 'Chroma',
    parent: 'flux1',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Chroma'],
      hfBaseModel: ['lodestones/Chroma'],
      hfTags: ['chroma'],
      // `chroma1` is the file name of the Comfy-Org repack (Chroma1-HD*.safetensors); 'chroma' alone misses it, as a digit follows
      pathHints: ['chroma', 'chroma1'],
    },
  },
  // --- Qwen-Image lineage -------------------------------------------------------------------------
  {
    id: 'qwen-image',
    label: 'Qwen-Image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Qwen'],
      hfBaseModel: ['Qwen/Qwen-Image'],
      pathHints: ['qwen-image', 'qwen_image'],
    },
  },
  {
    id: 'qwen-image-2.1',
    label: 'Qwen-Image 2.1',
    parent: 'qwen-image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Qwen 2.1'],
      hfBaseModel: ['Qwen/Qwen-Image-2.1', 'Qwen/Qwen-Image-2.1-Turbo'], // the base_model its HF fine-tunes, adapters and quantizations name
      pathHints: ['qwen-2.1', 'qwen_2.1', 'qwen-image-2.1', 'qwen_image_2.1'],
    },
  },
  {
    id: 'qwen-image-edit',
    label: 'Qwen-Image Edit',
    parent: 'qwen-image',
    modality: 'image',
    aliases: {
      // Civitai does not split Edit out from `baseModel: "Qwen"` (checked 2026-10-05).
      hfBaseModel: ['Qwen/Qwen-Image-Edit'],
      pathHints: ['qwen-edit', 'qwen_edit', 'qwen-image-edit', 'qwen_image_edit'],
    },
  },
  {
    id: 'qwen-image-edit-2509',
    label: 'Qwen-Image Edit 2509',
    parent: 'qwen-image-edit',
    modality: 'image',
    aliases: {
      hfBaseModel: ['Qwen/Qwen-Image-Edit-2509'],
      pathHints: ['qwen-image-edit-2509', 'qwen_image_edit_2509', 'edit-2509', 'edit2509'],
    },
  },
  {
    id: 'qwen-image-edit-2511',
    label: 'Qwen-Image Edit 2511',
    parent: 'qwen-image-edit',
    modality: 'image',
    aliases: {
      pathHints: ['qwen-image-edit-2511', 'qwen_image_edit_2511', 'edit-2511', 'edit2511'],
    },
  },
  // --- Wan Video -----------------------------------------------------------------------------
  {
    id: 'wan',
    label: 'Wan Video',
    modality: 'video',
    aliases: {
      civitaiBaseModel: ['Wan Video', 'Wan Video 1.3B t2v', 'Wan Video 14B t2v', 'Wan Video 14B i2v 480p', 'Wan Video 14B i2v 720p'],
      hfBaseModel: ['Wan-AI/Wan2.1-T2V-14B'],
      ggufArchitecture: ['wan'],
      pathHints: ['wan'],
    },
  },
  {
    id: 'wan2.1',
    label: 'Wan 2.1',
    parent: 'wan',
    modality: 'video',
    aliases: {
      pathHints: ['wan2.1', 'wan_2.1', 'wan-2.1'],
    },
  },
  {
    id: 'wan2.2',
    label: 'Wan 2.2',
    parent: 'wan',
    modality: 'video',
    aliases: {
      civitaiBaseModel: ['Wan Video 2.2 I2V-A14B', 'Wan Video 2.2 T2V-A14B', 'Wan Video 2.2 TI2V-5B'],
      hfBaseModel: ['Wan-AI/Wan2.2-T2V-A14B'],
      hfTags: ['wan2.2'],
      pathHints: ['wan2.2', 'wan_2.2', 'wan-2.2', 'wan22'],
    },
  },
  // --- MiniMax H3 (open weights, Comfy-Org/MiniMax-H3; its own architecture, not a Wan or LTX child) ---
  {
    id: 'minimax-h3',
    label: 'MiniMax H3',
    modality: 'video',
    aliases: {
      civitaiBaseModel: ['MiniMax H3'], // the exact Civitai `baseModel` string (checked 2026-10-13)
      hfBaseModel: ['MiniMaxAI/MiniMax-H3'],
      hfTags: ['minimax-h3'],
      pathHints: ['minimax_h3', 'minimax-h3', 'minimaxh3'], // `minimaxh3` is how the shipped style embeddings are named
    },
  },
  {
    // H3's audio VAE (audio_vae fp32): a different network from the video VAE, same model line
    id: 'minimax-h3-audio',
    label: 'MiniMax H3 audio',
    parent: 'minimax-h3',
    modality: 'audio',
    aliases: {
      pathHints: ['minimax_h3_audio'],
    },
  },
  {
    // MiniMax H3 Image (MiniMaxAI/MiniMax-H3-Image, 2026-11-10; Comfy-Org/MiniMax-H3-Image): the H3 DiT without its audio layers
    // and its own image VAE, sharing only H3's Qwen3-VL-32B text encoder. Not a child of `minimax-h3`: the video target accepts
    // everything within that family, and neither the DiT nor the VAE loads in a video workflow. The official card's own
    // base_model says MiniMaxAI/MiniMax-H3 (the encoder it reuses); the header signatures name the image files ahead of it.
    id: 'minimax-h3-image',
    label: 'MiniMax H3 Image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['MiniMax H3 Image'], // the exact Civitai `baseModel` string (in /api/v1/enums BaseModel, checked 2026-11-13)
      hfBaseModel: ['MiniMaxAI/MiniMax-H3-Image'],
      pathHints: ['minimax_h3_image', 'minimax-h3-image'],
      pathHintsShadow: ['minimax-h3'],
    },
  },
  // --- MiniMax Music 3 (a song model ComfyUI runs natively, Comfy-Org/MiniMax-Music-3; unrelated to H3 beyond the vendor) ---
  {
    id: 'minimax-music3',
    label: 'MiniMax Music 3',
    modality: 'audio',
    aliases: {
      civitaiBaseModel: ['MiniMax Music 3'], // the exact Civitai `baseModel` string (model 2855966, checked 2026-10-13)
      pathHints: ['minimax_music3', 'minimax-music3', 'minimaxmusic3', 'minimaxmusic'], // `minimaxMusic_v30_int8` is how Civitai names its files
    },
  },
  {
    // Music 3's own text encoder (text_encoders/minimax_music3_text_encoder_*, CLIPLoader type `minimax`): an autoregressive LM, not the DiT
    id: 'minimax-music3-text',
    label: 'MiniMax Music 3 text encoder',
    parent: 'minimax-music3',
    modality: 'text',
    aliases: {
      pathHints: ['minimax_music3_text_encoder', 'minimax-music3-text-encoder'],
    },
  },
  // --- Qwen3-TTS (Alibaba Qwen open-weight multilingual TTS family, Apache 2.0) ----------------
  {
    id: 'qwen3-tts',
    label: 'Qwen3-TTS',
    modality: 'audio',
    aliases: {
      hfTags: ['qwen3_tts', 'qwen-tts', 'qwen3-tts'],
      pathHints: ['qwen3-tts', 'qwen3_tts', 'qwen3tts'],
      pathHintsShadow: ['qwen3'],
    },
  },
  {
    id: 'qwen3-tts-design',
    label: 'Qwen3-TTS VoiceDesign',
    parent: 'qwen3-tts',
    modality: 'audio',
    aliases: {
      hfBaseModel: ['Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign'],
      pathHints: ['qwen3-tts-12hz-1.7b-voicedesign', 'qwen3-tts-voicedesign', 'qwen3_tts_voicedesign'],
      pathHintsShadow: ['qwen3'],
    },
  },
  {
    id: 'qwen3-tts-custom',
    label: 'Qwen3-TTS CustomVoice',
    parent: 'qwen3-tts',
    modality: 'audio',
    aliases: {
      hfBaseModel: ['Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', 'Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice'],
      pathHints: ['qwen3-tts-12hz-1.7b-customvoice', 'qwen3-tts-12hz-0.6b-customvoice', 'qwen3-tts-customvoice', 'qwen3_tts_customvoice'],
      pathHintsShadow: ['qwen3'],
    },
  },
  {
    id: 'qwen3-tts-base',
    label: 'Qwen3-TTS Base',
    parent: 'qwen3-tts',
    modality: 'audio',
    aliases: {
      hfBaseModel: ['Qwen/Qwen3-TTS-12Hz-1.7B-Base', 'Qwen/Qwen3-TTS-12Hz-0.6B-Base'],
      pathHints: ['qwen3-tts-12hz-1.7b-base', 'qwen3-tts-12hz-0.6b-base', 'qwen3-tts-base', 'qwen3_tts_base'],
      pathHintsShadow: ['qwen3'],
    },
  },
  {
    id: 'qwen3-tts-tokenizer',
    label: 'Qwen3-TTS Tokenizer 12Hz',
    parent: 'qwen3-tts',
    modality: 'audio',
    aliases: {
      hfBaseModel: ['Qwen/Qwen3-TTS-Tokenizer-12Hz'],
      hfTags: ['qwen3_tts_tokenizer_12hz'],
      pathHints: ['qwen3-tts-tokenizer-12hz', 'qwen3_tts_tokenizer_12hz', 'qwen3-tts-tokenizer'],
      pathHintsShadow: ['qwen3'],
    },
  },
  // --- 3D, video-to-video stills ------------------------------------------------------------
  {
    id: 'hunyuan3d',
    label: 'Hunyuan3D',
    modality: '3d',
    aliases: {
      // A dedicated 'Hunyuan3D' value now exists in Civitai's `BaseModel` enum (confirmed live
      // 2026-10-05, `GET /api/v1/enums`); earlier listings sampled inconsistently ("Hunyuan 1" /
      // "Other"), so both the dedicated value and that fallback vagueness can appear.
      civitaiBaseModel: ['Hunyuan3D'],
      hfBaseModel: ['tencent/Hunyuan3D-2', 'tencent/Hunyuan3D-2mv'],
      hfTags: ['hunyuan3d-2'],
      pathHints: ['hunyuan3d', 'hunyuan-3d', 'hunyuan_3d'],
    },
  },
  {
    id: 'svd',
    label: 'Stable Video Diffusion',
    modality: 'video',
    aliases: {
      civitaiBaseModel: ['SVD XT'],
      hfBaseModel: ['stabilityai/stable-video-diffusion-img2vid-xt'],
      pathHints: ['svd'],
    },
  },
  // --- Encoders (their own lineage so targets can require them) --------------------------------
  {
    id: 'clip-l',
    label: 'CLIP-L',
    modality: 'text',
    aliases: {
      hfBaseModel: ['openai/clip-vit-large-patch14'],
      pathHints: ['clip-l', 'clip_l', 'clipl'],
    },
  },
  {
    id: 'clip-g',
    label: 'CLIP-G (OpenCLIP bigG)',
    modality: 'image',
    aliases: {
      hfBaseModel: ['laion/CLIP-ViT-bigG-14-laion2B-39B-b160k'],
      pathHints: ['clip-g', 'clip_g', 'clipg', 'bigg', 'vit-bigg'],
    },
  },
  {
    id: 't5-xxl',
    label: 'T5-XXL',
    modality: 'text',
    aliases: {
      hfBaseModel: ['google/t5-v1_1-xxl'],
      pathHints: ['t5-xxl', 't5xxl', 't5_xxl'],
    },
  },
  {
    id: 'qwen2.5-vl',
    label: 'Qwen2.5-VL',
    modality: 'text',
    aliases: {
      hfBaseModel: ['Qwen/Qwen2.5-VL-7B-Instruct'],
      pathHints: ['qwen2.5-vl', 'qwen-2.5-vl', 'qwen_2.5_vl', 'qwen2.5vl'],
    },
  },
  {
    id: 'qwen3-vl',
    label: 'Qwen3-VL',
    parent: 'qwen3',
    modality: 'text',
    aliases: {
      // Qwen-Image 2.1's text encoder (Comfy-Org/Qwen-Image-2.1 text_encoders/qwen3vl_8b_bf16.safetensors)
      pathHints: ['qwen3vl', 'qwen3-vl', 'qwen3_vl'],
    },
  },
  {
    // MiniMax H3's text encoder (Comfy-Org/MiniMax-H3 text_encoders/qwen3vl_32b_nvfp4_awq): a Qwen3-VL, not an H3 model
    id: 'qwen3-vl-32b',
    label: 'Qwen3-VL 32B',
    parent: 'qwen3-vl',
    modality: 'text',
    aliases: {
      pathHints: ['qwen3vl_32b'],
    },
  },
  // --- Text (Strata) ---------------------------------------------------------------------------
  {
    id: 'qwen3',
    label: 'Qwen3',
    modality: 'text',
    aliases: {
      civitaiBaseModel: ['Qwen 3'], // confirmed live 2026-10-05 (`GET /api/v1/enums`)
      hfBaseModel: ['Qwen/Qwen3-8B', 'Qwen/Qwen3-8B-Base'],
      hfTags: ['qwen3'],
      ggufArchitecture: ['qwen3', 'qwen3moe'],
      pathHints: ['qwen3'],
    },
  },
  {
    id: 'qwen3.8-flash-next',
    label: 'Qwen3.8-Flash-Next',
    parent: 'qwen3',
    modality: 'text',
    aliases: {
      // OrcaRouter's Qwen3.8-Flash-Next-Uncensored IQ3_XXS shards (read 2026-10-05)
      ggufArchitecture: ['qwen4exp'],
      // the base_model its HF quantizations name (`base_model:quantized:Qwen/Qwen3.8-Flash-Next`, 2026-10-05)
      hfBaseModel: ['Qwen/Qwen3.8-Flash-Next'],
      pathHints: ['qwen3.8-flash-next', 'qwen3-8-flash-next', 'flash-next'],
    },
  },
  {
    // MOSS-Image's text encoder (Qwen3.5-9B: gated linear-attention layers beside a vision tower). A Qwen3 descendant:
    // the ancestor claim of a Qwen3 signature never outvotes it, and a Qwen3.5 GGUF is a different model from Qwen3
    id: 'qwen3.5',
    label: 'Qwen3.5',
    parent: 'qwen3',
    modality: 'text',
    aliases: {
      pathHints: ['qwen3.5', 'qwen3_5'],
    },
  },
  // --- Qwen-Image intermediate release (Civitai lists it apart from "Qwen 2.1") -----------------
  {
    id: 'qwen-image-2',
    label: 'Qwen-Image 2',
    parent: 'qwen-image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Qwen 2'],
      pathHints: ['qwen-image-2', 'qwen_image_2', 'qwen-2'],
    },
  },
  // --- LTX Video (Lightricks) ---------------------------------------------------------------
  {
    id: 'ltxv',
    label: 'LTX Video',
    modality: 'video',
    aliases: {
      // Confirmed live 2026-10-05 against `GET /api/v1/enums` (`BaseModel`) and `models?query=LTX`:
      // 'LTXV', 'LTXV2', 'LTXV 2.3', 'LTXV 2.5' are the real strings (not 'LTX-2'/'LTX2').
      civitaiBaseModel: ['LTXV', 'LTXV2', 'LTXV 2.3', 'LTXV 2.5'],
      hfBaseModel: ['Lightricks/LTX-Video'],
      pathHints: ['ltxv', 'ltx-video', 'ltx_video', 'ltx2', 'ltx-2'],
    },
  },
  // --- Hunyuan Video (distinct modality/lineage from the Hunyuan3D models below) ---------------
  {
    id: 'hunyuan-video',
    label: 'Hunyuan Video',
    modality: 'video',
    aliases: {
      civitaiBaseModel: ['Hunyuan Video'],
      hfBaseModel: ['tencent/HunyuanVideo'],
      pathHints: ['hunyuan-video', 'hunyuanvideo', 'hunyuan_video'],
    },
  },
  // --- Flux.2 (BFL's next generation; a sibling of Flux.1, not a child — separate Civitai enum
  // values, no shared tensor evidence on file) ---------------------------------------------------
  {
    id: 'flux2',
    label: 'Flux.2',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Flux.2 D', 'Flux.2 Klein 9B', 'Flux.2 Klein 9B-base', 'Flux.2 Klein 4B', 'Flux.2 Klein 4B-base'],
      hfBaseModel: ['black-forest-labs/FLUX.2-dev'],
      pathHints: ['flux2', 'flux.2', 'flux-2', 'flux_2'],
    },
  },
  // --- Image engines of 2026-10 (checked 2026-10-19: the Civitai enum, the Hub's base_model lists, and the pinned files'
  // headers in signatures.ts). Each is its own architecture; none is a FLUX.2 or Z-Image child by name alone ----------
  {
    // BFL, 2026-10-15: a 5.6B image transformer with Qwen3-VL-4B as its text encoder and the FLUX.2 VAE; the distilled
    // and base checkpoints are one family (their recipes are keyed by file in sampling.json)
    id: 'flux3-klein',
    label: 'FLUX 3 Image Klein',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Flux.3 Klein', 'Flux.3 Klein-base', 'Flux.3'], // `Flux.3` is what its LoRAs carry
      hfBaseModel: ['black-forest-labs/flux-3-image-klein', 'black-forest-labs/flux-3-image-klein-base'],
      pathHints: ['flux3-image-klein', 'flux3-klein', 'flux3_klein'],
    },
  },
  {
    // OpenMOSS, 2026-10-16: a 5B image transformer (Apache-2.0); its encoder is Qwen3.5-9B, its VAE the FLUX.2 one
    id: 'moss-image',
    label: 'MOSS-Image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['MOSS Image', 'MOSS Image Base'],
      hfBaseModel: ['OpenMOSS-Team/MOSS-Image-SFT', 'OpenMOSS-Team/MOSS-Image-Base'],
      pathHints: ['moss-image', 'moss_image'],
    },
  },
  {
    // Bria, 2026-10: an 8B single-stream DiT (44 blocks, width 3584) with Perceiver gist layers and VLM cross-attention; Qwen3-VL-4B
    // is its text encoder and the FLUX.2 VAE its VAE. The dev and edit-turbo checkpoints are one family
    id: 'fibo2',
    label: 'FIBO 2.0',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Fibo 2.0', 'Fibo 2.0 Turbo'],
      hfBaseModel: ['briaai/Fibo-2.0-dev', 'briaai/Fibo-2.0-edit-turbo'],
      pathHints: ['fibo2', 'fibo-2', 'fibo_2'],
    },
  },
  {
    // CircleStone Labs with Comfy Org: a 2B Cosmos-Predict2 transformer with an LLM adapter (Qwen3-0.6B, T5 vocabulary)
    id: 'anima',
    label: 'Anima',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Anima'],
      hfBaseModel: ['circlestone-labs/Anima'],
      pathHints: ['anima'],
    },
  },
  {
    // Tongyi-MAI: a 6B transformer in Lumina 2's layout (Z-Image's hidden size is 3840; Lumina 2's is 2304). Turbo and
    // base are its children: they share one workflow family, and their LoRAs fit by the family
    id: 'z-image',
    label: 'Z-Image',
    modality: 'image',
    aliases: {
      pathHints: ['z-image', 'z_image'],
    },
  },
  {
    id: 'z-image-turbo',
    label: 'Z-Image Turbo',
    parent: 'z-image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['ZImageTurbo'],
      hfBaseModel: ['Tongyi-MAI/Z-Image-Turbo'],
      pathHints: ['z-image-turbo', 'z_image_turbo'],
    },
  },
  {
    id: 'z-image-base',
    label: 'Z-Image base',
    parent: 'z-image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['ZImageBase'],
      hfBaseModel: ['Tongyi-MAI/Z-Image'],
      pathHints: ['z-image-base', 'z_image_base'],
    },
  },
  {
    // HiDream-AI, 2026-09: an 8B Qwen3-VL-based checkpoint (MIT). Civitai's `HiDream` is HiDream I1, a different family
    id: 'hidream-o1',
    label: 'HiDream-O1',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['HiDream-O1'],
      hfBaseModel: ['HiDream-ai/HiDream-O1-Image', 'HiDream-ai/HiDream-O1-Image-Dev'],
      pathHints: ['hidream-o1', 'hidream_o1', 'hidreamo1'],
    },
  },
  {
    // Ideogram, 2026-06-03: open weights; Civitai uses 'Ideogram 4.0' for checkpoints, LoRAs, and fine-tunes
    id: 'ideogram4',
    label: 'Ideogram 4',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Ideogram 4.0'],
      hfBaseModel: ['ideogram-ai/ideogram-4-fp8', 'Comfy-Org/Ideogram-4'],
      pathHints: ['ideogram4', 'ideogram-4', 'ideogram_4'],
    },
  },
  {
    // Ideogram 4.6 Dev (2026-12-09): 9.3B single-stream DiT with ref_latent_proj for multi-turn Snapback editing,
    // Qwen3-VL-8B text encoder (+ magic-prompt LoRA), and FLUX.2 VAE. Distinct from Ideogram 4 (no unconditional twin)
    id: 'ideogram4.6',
    label: 'Ideogram 4.6',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Ideogram 4.6'],
      hfBaseModel: ['ideogram-ai/Ideogram-4.6-dev', 'ideogram-ai/Ideogram-4.6-dev-Comfy'],
      pathHints: ['ideogram4.6', 'ideogram-4.6', 'ideogram_4.6', 'ideogram46'],
      pathHintsShadow: ['ideogram4'],
    },
  },
  {
    // InclusionAI Ming-Image Design (MIT): 6B NextDiT with Ling-mini-2.0 text encoder and Ming VAE
    id: 'ming-image',
    label: 'Ming-Image',
    modality: 'image',
    aliases: {
      pathHints: ['ming-image', 'ming_image'],
    },
  },
  {
    id: 'ming-image-0.2',
    label: 'Ming-Image 0.2 Design',
    parent: 'ming-image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Ming Image Design 0.1', 'Ming Image Design 0.2'],
      hfBaseModel: ['inclusionAI/Ming-Image-0.2-Design', 'inclusionAI/Ming-Image-0.1-Design', 'Comfy-Org/Ming-Image'],
      pathHints: ['ming-image-0.2', 'ming_image_0.2'],
      pathHintsShadow: ['ming-image'],
    },
  },
  {
    id: 'ming-image-0.2-layer',
    label: 'Ming-Image 0.2 Design Layer',
    parent: 'ming-image',
    modality: 'image',
    aliases: {
      civitaiBaseModel: ['Ming Image Design Layer 0.1', 'Ming Image Design Layer 0.2'],
      hfBaseModel: ['inclusionAI/Ming-Image-0.2-Design-Layer', 'inclusionAI/Ming-Image-0.1-Design-Layer'],
      pathHints: ['ming-image-0.2-layer', 'ming_image_0.2_design_layer', 'ming-image-layer'],
      pathHintsShadow: ['ming-image', 'ming-image-0.2'],
    },
  },
  {
    // Ming-Image's Ling-mini-2.0 MLLM + Qwen2 connector text encoder
    id: 'ling-mini-2.0',
    label: 'Ling Mini 2.0',
    modality: 'text',
    aliases: {
      pathHints: ['ling_mini_2.0', 'ling-mini-2.0', 'ling_mini'],
      pathHintsShadow: ['ming-image', 'ming-image-0.2', 'ming-image-0.2-layer'],
    },
  },
  {
    // SenseNova U1 (SenseTime, Apache 2.0): unified Mixture-of-Tokens (MoT) generation and editing
    id: 'sensenova-u1',
    label: 'SenseNova U1',
    modality: 'image',
    aliases: {
      pathHints: ['sensenova-u1', 'sensenova_u1'],
    },
  },
  {
    id: 'sensenova-u1.6',
    label: 'SenseNova U1.6',
    parent: 'sensenova-u1',
    modality: 'image',
    aliases: {
      hfBaseModel: ['sensenova/SenseNova-U1.6-8B-MoT', 'Comfy-Org/SenseNova-U1'],
      pathHints: ['sensenova-u1.6', 'sensenova_u1.6', 'sensenova-u16', 'sensenova_u16'],
      pathHintsShadow: ['sensenova-u1'],
    },
  },
  {
    // Kandinsky ImageSR 2.0 (MIT): 1-step tiled diffusion super-resolution transformer + FLUX.1 VAE
    id: 'kandinsky-imagesr',
    label: 'Kandinsky ImageSR 2.0',
    modality: 'image',
    aliases: {
      hfBaseModel: [
        'kandinskylab/Kandinsky-ImageSR-2.0',
        'kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot',
        'kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot',
      ],
      pathHints: ['kandinsky-imagesr', 'kandinsky_imagesr', 'kandinsky-image-sr'],
    },
  },
  {
    // Pile-T5 XL: the T5 encoder stack at width 2048, which Pony V7 (and AuraFlow) load as its text encoder. Flux and
    // Chroma use the width-4096 T5-XXL, so the two never share a family. A width-2048 T5 of another lineage would read as this too
    id: 'pile-t5-xl',
    label: 'Pile-T5 XL',
    modality: 'text',
    aliases: {
      pathHints: ['pile-t5-xl', 'pile_t5_xl'],
    },
  },
  // --- 3D (Trellis, alongside the existing Hunyuan3D family) ------------------------------------
  {
    id: 'trellis',
    label: 'TRELLIS',
    modality: '3d',
    aliases: {
      civitaiBaseModel: ['Trellis.2'], // confirmed live 2026-10-05 (`GET /api/v1/enums`)
      hfBaseModel: ['microsoft/TRELLIS-image-large'],
      pathHints: ['trellis'],
    },
  },
]

const BY_ID = new Map(FAMILIES.map((f) => [f.id, f]))

export function getFamily(id: string): Family | undefined {
  return BY_ID.get(id)
}

/** Self first, then ancestors to the root. */
export function familyLineage(id: string): string[] {
  const lineage: string[] = []
  let current = BY_ID.get(id)
  const seen = new Set<string>()
  while (current && !seen.has(current.id)) {
    lineage.push(current.id)
    seen.add(current.id)
    current = current.parent ? BY_ID.get(current.parent) : undefined
  }
  return lineage
}

/** Every known family that is one of `ids` or descends from one of them, plus any unknown id as itself. */
export function familiesWithin(ids: readonly string[]): string[] {
  const wanted = new Set(ids)
  const within = FAMILIES.filter((family) => familyLineage(family.id).some((id) => wanted.has(id))).map((family) => family.id)
  return [...new Set([...within, ...ids])]
}

/** Is `familyId` the same as, or a descendant anywhere under, `ancestorId`? */
export function isWithin(familyId: string | null, ancestorId: string): boolean {
  if (!familyId) return false
  return familyLineage(familyId).includes(ancestorId)
}

// --- Evidence ----------------------------------------------------------------------------------

const CIVITAI_BASE_MODEL_TO_FAMILY = new Map<string, string>()
for (const family of FAMILIES) {
  for (const label of family.aliases.civitaiBaseModel ?? []) {
    CIVITAI_BASE_MODEL_TO_FAMILY.set(label.toLowerCase(), family.id)
  }
}

/** Civitai's `baseModel` string (e.g. `'Illustrious'`, `'SDXL 1.0'`, `'Flux.1 D'`) → family id. */
export function familyFromCivitaiBaseModel(label: string): string | null {
  return CIVITAI_BASE_MODEL_TO_FAMILY.get(label.trim().toLowerCase()) ?? null
}

const HF_BASE_MODEL_TO_FAMILY = new Map<string, string>()
const HF_TAG_TO_FAMILY = new Map<string, string>()
for (const family of FAMILIES) {
  for (const repo of family.aliases.hfBaseModel ?? []) {
    HF_BASE_MODEL_TO_FAMILY.set(repo.toLowerCase(), family.id)
  }
  for (const tag of family.aliases.hfTags ?? []) {
    HF_TAG_TO_FAMILY.set(tag.toLowerCase(), family.id)
  }
}

/**
 * Hugging Face model-card evidence → family claims (weights per docs/compatibility.md §4:
 * `base_model` 0.8, tags 0.4). `pipelineTag`/`libraryName` are accepted for interface
 * completeness (a future, more specific mapping may use them) but do not currently assert a
 * family on their own — they are too coarse (`text-to-image` / `diffusers` span many families).
 */
export function familyFromHf(
  input: { repo?: string; baseModel?: string | string[]; tags?: string[]; pipelineTag?: string; libraryName?: string },
): { family: string | null; claims: Claim[] } {
  const claims: Claim[] = []
  if (input.repo) {
    const repoFamily = HF_BASE_MODEL_TO_FAMILY.get(input.repo.toLowerCase())
    if (repoFamily) claims.push({ attr: 'family', value: repoFamily, from: `hf.repo:${input.repo}`, weight: 0.9 })
  }
  const baseModels = input.baseModel == null ? [] : Array.isArray(input.baseModel) ? input.baseModel : [input.baseModel]
  for (const repo of baseModels) {
    const familyId = HF_BASE_MODEL_TO_FAMILY.get(repo.toLowerCase())
    if (familyId) claims.push({ attr: 'family', value: familyId, from: `hf.base_model:${repo}`, weight: 0.8 })
  }
  for (const tag of input.tags ?? []) {
    const familyId = HF_TAG_TO_FAMILY.get(tag.toLowerCase())
    if (familyId) claims.push({ attr: 'family', value: familyId, from: `hf.tags:${tag}`, weight: 0.4 })
  }
  if (input.libraryName) {
    const libFamily = HF_TAG_TO_FAMILY.get(input.libraryName.toLowerCase())
    if (libFamily) claims.push({ attr: 'family', value: libFamily, from: `hf.library:${input.libraryName}`, weight: 0.5 })
  }
  const best = claims.reduce<Claim | null>((a, b) => (a == null || b.weight > a.weight ? b : a), null)
  return { family: best?.value ?? null, claims }
}

/**
 * ModelScope model-card evidence → family claims (`repo`, `baseModel`, `tags`). Reuses the HF
 * repo/tag tables alongside direct family matching.
 */
export function familyFromModelScope(
  input: { repo?: string; baseModel?: string | string[]; tags?: string[]; task?: string; libraries?: string[] },
): { family: string | null; claims: Claim[] } {
  const claims: Claim[] = []
  if (input.repo) {
    const repoFamily = HF_BASE_MODEL_TO_FAMILY.get(input.repo.toLowerCase())
    if (repoFamily) claims.push({ attr: 'family', value: repoFamily, from: `modelscope.repo:${input.repo}`, weight: 0.9 })
  }
  const baseModels = input.baseModel == null ? [] : Array.isArray(input.baseModel) ? input.baseModel : [input.baseModel]
  for (const base of baseModels) {
    const familyId = HF_BASE_MODEL_TO_FAMILY.get(base.toLowerCase()) ?? CIVITAI_BASE_MODEL_TO_FAMILY.get(base.trim().toLowerCase())
    if (familyId) claims.push({ attr: 'family', value: familyId, from: `modelscope.base_model:${base}`, weight: 0.8 })
  }
  for (const tag of input.tags ?? []) {
    const familyId = HF_TAG_TO_FAMILY.get(tag.toLowerCase()) ?? CIVITAI_BASE_MODEL_TO_FAMILY.get(tag.trim().toLowerCase())
    if (familyId) claims.push({ attr: 'family', value: familyId, from: `modelscope.tags:${tag}`, weight: 0.4 })
  }
  for (const lib of input.libraries ?? []) {
    const libFamily = HF_TAG_TO_FAMILY.get(lib.toLowerCase())
    if (libFamily) claims.push({ attr: 'family', value: libFamily, from: `modelscope.library:${lib}`, weight: 0.5 })
  }
  const best = claims.reduce<Claim | null>((a, b) => (a == null || b.weight > a.weight ? b : a), null)
  return { family: best?.value ?? null, claims }
}

// --- Curated family per source model ------------------------------------------------------------

/**
 * A family a source model's own metadata gets wrong or leaves out, curated per model (never per name). Keys are source
 * model keys as `sampling.json` writes them (`civitai:<modelId>`). bigASP v2.0 (model 502468, versions 991916 and 558487)
 * is filed under Civitai's `SDXL 1.0`; bigASP v2.5 (model 1789765, version 2025412) under `Other`. Checked 2026-10-19.
 */
export const MODEL_FAMILY_OVERRIDES: Record<string, string> = {
  'civitai:502468': 'bigasp',
  'civitai:1789765': 'bigasp',
}

/** The weight of a curated family claim: above a Civitai `baseModel` (0.8), so the curated family answers for its model, and the SDXL claims it descends from agree through lineage. */
export const CURATED_FAMILY_WEIGHT = 0.9

/** The family claim a curated source model carries, or null when the source is not in the table. */
export function familyOverrideClaim(sourceKey: string): Claim | null {
  const family = Object.hasOwn(MODEL_FAMILY_OVERRIDES, sourceKey) ? MODEL_FAMILY_OVERRIDES[sourceKey] : null
  return family ? { attr: 'family', value: family, from: `override:${sourceKey}`, weight: CURATED_FAMILY_WEIGHT } : null
}
