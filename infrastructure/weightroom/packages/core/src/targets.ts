/**
 * Targets and fit (docs/compatibility.md §5). These five are the illustrative set the brief
 * asks for; a host (AIStudio) registers its own targets as data the same shape — nothing here is
 * family-specific code.
 */

import type { Fit, FitLevel, Format, Kind, Target, TargetPlan, TargetRule } from './types.ts'
import { isWithin } from './families.ts'

export const TARGETS: Target[] = [
  {
    id: 'comfyui/qwen-image-2.1',
    label: 'ComfyUI — Qwen-Image 2.1',
    view: 'comfyui',
    accepts: [
      {
        // a .gguf DiT loads through ComfyUI-GGUF's UnetLoaderGGUF (the app's Qwen-Image workflows take `model_gguf`)
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { is: 'qwen-image-2.1' },
        formats: ['safetensors', 'gguf'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'qwen-image' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'qwen3-vl' }, fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'qwen-image' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    id: 'comfyui/qwen-image-edit',
    label: 'ComfyUI — Qwen-Image Edit',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'qwen-image-edit' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'qwen-image-edit' }, fit: 'native',
      },
      {
        id: 'lora-base', role: 'lora', kind: 'lora', family: { within: 'qwen-image' }, fit: 'compatible',
        note: 'trained for Qwen-Image, not Qwen-Image Edit — the dual-stream edit blocks may not receive it',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'qwen2.5-vl' }, fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'qwen-image' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    id: 'comfyui/sdxl-illustrious',
    label: 'ComfyUI — SDXL Illustrious',
    view: 'comfyui',
    accepts: [
      {
        id: 'checkpoint', role: 'checkpoint', kind: 'checkpoint', family: { within: 'illustrious' }, fit: 'native',
      },
      {
        id: 'checkpoint-sdxl', role: 'checkpoint', kind: 'checkpoint', family: { within: 'sdxl' }, fit: 'compatible',
        note: 'SDXL base; Illustrious LoRAs and prompts may behave differently',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'illustrious' }, fit: 'native',
      },
      {
        id: 'lora-pony', role: 'lora', kind: 'lora', family: { within: 'pony' }, fit: 'compatible',
        note: 'trained on Pony prompt style',
      },
      {
        id: 'lora-sdxl', role: 'lora', kind: 'lora', family: { within: 'sdxl' }, fit: 'compatible',
        note: 'generic SDXL LoRA; may behave differently on Illustrious',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'sdxl' }, fit: 'native',
      },
      {
        id: 'embedding', role: 'embedding', kind: 'embedding', family: { within: 'sdxl' }, fit: 'native',
      },
      {
        id: 'controlnet', role: 'controlnet', kind: 'controlnet', family: { within: 'sdxl' }, fit: 'native',
      },
    ],
    requires: [{ role: 'checkpoint', rule: 'checkpoint' }],
    recommends: [{ role: 'vae', rule: 'vae', note: 'most checkpoints bake a VAE in; a standalone SDXL VAE lets workflows pick it explicitly' }],
  },
  {
    id: 'comfyui/flux1-dev',
    label: 'ComfyUI — Flux.1 dev',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'flux1-dev' }, fit: 'native',
      },
      {
        id: 'model-flux1', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'flux1' },
        fit: 'compatible', note: 'a different Flux.1 variant — weights differ from Flux.1 dev',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'flux1-dev' }, fit: 'native',
      },
      {
        id: 'lora-flux1', role: 'lora', kind: 'lora', family: { within: 'flux1' }, fit: 'compatible',
        note: 'trained for a different Flux.1 variant',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'flux1' }, fit: 'native',
      },
      {
        id: 'clip-l', role: 'clip-l', kind: 'text-encoder', family: { is: 'clip-l' }, fit: 'native',
      },
      {
        id: 't5-xxl', role: 't5-xxl', kind: 'text-encoder', family: { is: 't5-xxl' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'clip-l', rule: 'clip-l' },
      { role: 't5-xxl', rule: 't5-xxl' },
    ],
  },
  {
    // Krea 2 checkpoints carry only `model.diffusion_model.*` tensors (no baked VAE or text
    // encoder — see comfy/supported_models.py `Krea2`: `vae_key_prefix`/`text_encoder_key_prefix`
    // are only consulted when those tensors are present in the checkpoint; the local fixtures
    // have neither). The DiT reuses Wan2.1's latent format (`latent_formats.Wan21`) and is
    // conditioned by a 12-layer tap of Qwen3-VL-4B (`comfy/text_encoders/krea2.py`, model_type
    // `qwen3vl_4b` — the existing `qwen3-vl` family's `pathHints` already cover `qwen3vl`).
    id: 'comfyui/krea2',
    label: 'ComfyUI — Krea 2',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'krea2' }, fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'krea2' }, fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'qwen-image' }, fit: 'native',
        note: 'Qwen-Image\'s VAE (Wan 2.1 latent format), as Comfy-Org/Krea-2 ships it; Krea 2 files carry no VAE',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3-vl' }, fit: 'native',
        note: 'Qwen3-VL-4B (Comfy-Org/Krea-2 ships it fp8 scaled), 12-layer hidden-state tap',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'vae', rule: 'vae' },
      { role: 'text-encoder', rule: 'text-encoder' },
    ],
  },
  {
    // MiniMax H3 (Comfy-Org/MiniMax-H3): the Ref2VA/FL2VA DiT (UNETLoader detects it by its video and audio
    // patch projections), its Qwen3-VL-32B text encoder and two VAEs (video, audio). LoRAs apply to the DiT; the Fun ControlNet patch and the style embeddings are optional.
    id: 'comfyui/minimax-h3',
    label: 'ComfyUI — MiniMax H3',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'minimax-h3' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'minimax-h3' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'qwen3-vl-32b' }, fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'minimax-h3' }, fit: 'native',
        note: 'the H3 video VAE',
      },
      {
        id: 'audio-vae', role: 'audio-vae', kind: 'vae', family: { is: 'minimax-h3-audio' }, fit: 'native',
        note: 'the H3 audio VAE',
      },
      {
        id: 'control-patch', role: 'control-patch', kind: 'model-patch', family: { within: 'minimax-h3' },
        formats: ['safetensors'], fit: 'native',
        note: 'the Fun ControlNet (ModelPatchLoader, model_patches/): pose, depth, canny, inpaint and more',
      },
      {
        id: 'embedding', role: 'embedding', kind: 'embedding', family: { within: 'minimax-h3' }, fit: 'native',
        note: 'a style embedding, written embedding:minimaxh3_<name> in the prompt',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
      { role: 'audio-vae', rule: 'audio-vae' },
    ],
  },
  {
    // MiniMax H3 Image (Comfy-Org/MiniMax-H3-Image): the image DiT (UNETLoader), H3's own Qwen3-VL-32B text encoder (CLIPLoader
    // type `minimax`, the file the video target uses) and the image VAE, which is not the video VAE.
    id: 'comfyui/minimax-h3-image',
    label: 'ComfyUI — MiniMax H3 Image',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'minimax-h3-image' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'minimax-h3-image' }, fit: 'native',
      },
      {
        id: 'lora-h3', role: 'lora', kind: 'lora', family: { within: 'minimax-h3' }, fit: 'compatible',
        note: 'trained for MiniMax H3 video — the same blocks take its weights, but the 6-step image model may answer them differently',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'qwen3-vl-32b' }, fit: 'native',
        note: 'the unchanged MiniMax H3 encoder (Comfy-Org ships it NVFP4 and INT8 ConvRot)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'minimax-h3-image' }, fit: 'native',
        note: 'the H3 Image VAE (16x, 24 channels); the H3 video VAE does not fit',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // MiniMax Music 3 (Comfy-Org/MiniMax-Music-3): the song DiT (UNETLoader), its own text encoder (CLIPLoader type
    // `minimax`) and its audio VAE, the DAV (VAELoader). No LoRAs exist yet; the role keeps the door open.
    id: 'comfyui/minimax-music3',
    label: 'ComfyUI — MiniMax Music 3',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'minimax-music3' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'minimax-music3' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'minimax-music3-text' }, fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'minimax-music3' }, fit: 'native',
        note: 'the Music 3 audio VAE (DAV)',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // FLUX 3 Image Klein (Comfy-Org/flux-3-image-klein-comfy): the distilled and base DiTs (UNETLoader, KSampler), the Qwen3-VL-4B
    // encoder (CLIPLoader type flux3) and the FLUX.2 VAE. LoRAs run on either DiT; references and layout are workflow features
    id: 'comfyui/flux3-klein',
    label: 'ComfyUI — FLUX 3 Image Klein',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'flux3-klein' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'flux3-klein' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3-vl' }, fit: 'native',
        note: 'Qwen3-VL-4B-Instruct (Comfy-Org ships it int8 ConvRot)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux2' }, fit: 'native',
        note: 'the FLUX.2 VAE, shared with MOSS-Image and Ideogram 4',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // MOSS-Image (Comfy-Org/MOSS-Image): the SFT and base DiTs, the Qwen3.5-9B encoder (CLIPLoader type moss_image) and the
    // FLUX.2 VAE. Its layout prompts (bounding boxes) are a workflow feature, not a target rule
    id: 'comfyui/moss-image',
    label: 'ComfyUI — MOSS-Image',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'moss-image' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'moss-image' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3.5' }, fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux2' }, fit: 'native',
        note: 'the FLUX.2 VAE (the template loads its small variant)',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // FIBO 2.0 (Comfy-Org/Fibo-2.0): the dev and edit-turbo DiTs (bf16 or int8 ConvRot, UNETLoader), the Qwen3-VL-4B encoder
    // and the FLUX.2 VAE. LoRAs run on its DiTs
    id: 'comfyui/fibo2',
    label: 'ComfyUI — FIBO 2.0',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: 'diffusion-model', family: { within: 'fibo2' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'fibo2' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3-vl' }, fit: 'native',
        note: 'Qwen3-VL-4B',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux2' }, fit: 'native',
        note: 'the FLUX.2 VAE, shared with Klein and MOSS-Image',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // Anima (circlestone-labs/Anima with Comfy Org): the aesthetic, base and turbo DiTs (UNETLoader), Qwen3-0.6B (CLIPLoader
    // type stable_diffusion) and the Qwen-Image VAE, which the existing Krea 2 entry already carries
    id: 'comfyui/anima',
    label: 'ComfyUI — Anima',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'anima' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'anima' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3' }, fit: 'native',
        note: 'Qwen3-0.6B base (qwen_3_06b_base), beside the LLM adapter that reads T5 tokens',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'qwen-image' }, fit: 'native',
        note: 'the Qwen-Image VAE (Wan 2.1 latent format), as Anima and Krea 2 ship it',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // Z-Image Turbo and base (Comfy-Org/z_image_turbo, Comfy-Org/z_image): one DiT family, Qwen3-4B (CLIPLoader type lumina2),
    // the FLUX.1 VAE, and the Fun ControlNet Union as an optional model patch (ModelPatchLoader). LoRAs of either child fit
    id: 'comfyui/z-image',
    label: 'ComfyUI — Z-Image',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'z-image' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'z-image' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3' }, fit: 'native',
        note: 'Qwen3-4B (qwen_3_4b)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux1' }, fit: 'native',
        note: 'the FLUX.1 autoencoder (ae.safetensors), byte-identical to Chroma\'s',
      },
      {
        id: 'control-patch', role: 'control-patch', kind: 'model-patch', family: { within: 'z-image' },
        formats: ['safetensors'], fit: 'native',
        note: 'the Fun ControlNet Union (ModelPatchLoader): pose, depth, canny, HED and MLSD',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // HiDream-O1 (Comfy-Org/HiDream-O1-Image): a checkpoint that carries its own language model and VAE, so nothing else is
    // required (CheckpointLoaderSimple). Its Gemma prompt enhancer is an optional extra and is not modelled
    id: 'comfyui/hidream-o1',
    label: 'ComfyUI — HiDream-O1',
    view: 'comfyui',
    accepts: [
      {
        id: 'checkpoint', role: 'checkpoint', kind: 'checkpoint', family: { within: 'hidream-o1' },
        formats: ['safetensors'], fit: 'native',
      },
    ],
    requires: [{ role: 'checkpoint', rule: 'checkpoint' }],
  },
  {
    // Ideogram 4 (Comfy-Org/Ideogram-4): the conditional DiT and its unconditional twin (both family ideogram4; the workflow
    // loads both), the Qwen3-VL-8B encoder (CLIPLoader type ideogram4) and the FLUX.2 VAE. A spike before any engine uses it
    id: 'comfyui/ideogram4',
    label: 'ComfyUI — Ideogram 4',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'ideogram4' },
        formats: ['safetensors'], fit: 'native',
        note: 'the conditional DiT or its unconditional twin; the workflow loads both',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3-vl' }, fit: 'native',
        note: 'Qwen3-VL-8B (qwen3vl_8b_fp8_scaled)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux2' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // Ideogram 4.6 Dev (ideogram-ai/Ideogram-4.6-dev-Comfy): single-stream 9.3B DiT (no unconditional twin),
    // Qwen3-VL-8B encoder (CLIPLoader type ideogram4) + optional magic-prompt LoRA, and FLUX.2 VAE
    id: 'comfyui/ideogram4.6',
    label: 'ComfyUI — Ideogram 4.6',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'ideogram4.6' },
        formats: ['safetensors', 'gguf'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'ideogram4.6' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3-vl' }, fit: 'native',
        note: 'Qwen3-VL-8B (qwen3vl_8b_int8_convrot or bf16)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux2' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // Ming-Image 0.2 Design (Comfy-Org/Ming-Image): 6B NextDiT, Ling-mini-2.0 text encoder, Ming VAE
    id: 'comfyui/ming-image-0.2',
    label: 'ComfyUI — Ming-Image 0.2 Design',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { is: 'ming-image-0.2' },
        formats: ['safetensors', 'gguf'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'ming-image' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'ling-mini-2.0' }, fit: 'native',
        note: 'Ling Mini 2.0 (ming_image_0.2_ling_mini_2.0_w4a8 or int8_convrot)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'ming-image' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // Ming-Image 0.2 Design Layer: RGBA layer decomposition model (uses the Layer Ling Mini 2.0 text encoder)
    id: 'comfyui/ming-image-0.2-layer',
    label: 'ComfyUI — Ming-Image 0.2 Design Layer',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { is: 'ming-image-0.2-layer' },
        formats: ['safetensors', 'gguf'], fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'ling-mini-2.0' }, fit: 'native',
        note: 'Ling Mini 2.0 Layer (ming_image_0.2_ling_mini_2.0_layer_w4a8 or int8_convrot)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { within: 'ming-image' }, fit: 'native',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // SenseNova U1.6 (Comfy-Org/SenseNova-U1): unified 8B+8B MoT checkpoint (baked text/image + VAE) + optional 8-step Turbo LoRA
    id: 'comfyui/sensenova-u1.6',
    label: 'ComfyUI — SenseNova U1.6',
    view: 'comfyui',
    accepts: [
      {
        id: 'checkpoint', role: 'checkpoint', kind: ['checkpoint', 'diffusion-model'], family: { within: 'sensenova-u1.6' },
        formats: ['safetensors', 'gguf'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'sensenova-u1.6' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { within: 'qwen3.5' }, fit: 'native',
        note: 'Optional prompt-expansion Qwen3.5 encoder',
      },
    ],
    requires: [{ role: 'checkpoint', rule: 'checkpoint' }],
  },
  {
    // Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0): 1-step tiled diffusion upscaler + FLUX.1 VAE
    id: 'comfyui/kandinsky-imagesr',
    label: 'ComfyUI — Kandinsky ImageSR 2.0',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'upscaler'], family: { is: 'kandinsky-imagesr' },
        formats: ['safetensors', 'gguf'], fit: 'native',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux1' }, fit: 'native',
      },
    ],
    requires: [{ role: 'model', rule: 'model' }],
  },
  {
    // Pony V7 (purplesmartai/pony-v7-base): an AuraFlow DiT with its own Pile-T5 XL encoder (text_encoder/, UMT5 config, 32128
    // tokens) and the SDXL VAE (AuraFlow's latent format is SDXL's). LoRAs trained on Pony V7 are native; AuraFlow's are compatible
    id: 'comfyui/ponyv7',
    label: 'ComfyUI — Pony V7',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'pony-v7' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'pony-v7' }, fit: 'native',
      },
      {
        id: 'lora-auraflow', role: 'lora', kind: 'lora', family: { within: 'auraflow' }, fit: 'compatible',
        note: 'trained for AuraFlow, not Pony V7',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 'pile-t5-xl' }, fit: 'native',
        note: 'the Pile-T5 XL encoder (text_encoder/model.fp16.safetensors), loaded as Pile-T5 XL',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'sdxl' }, fit: 'compatible',
        note: 'the SDXL VAE architecture (scaling 0.13025); its config names fal/AuraFlow, not the SDXL repository, so the match is compatible, not verified identical',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    // Chroma1-HD (Comfy-Org/Chroma1-HD_repackaged, lodestones/Chroma): a FLUX.1-schnell-derived DiT with the T5-XXL encoder and
    // the FLUX.1 VAE. Flux LoRAs are not offered: their compatibility is unverified (plan Part C §6)
    id: 'comfyui/chroma',
    label: 'ComfyUI — Chroma',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: ['diffusion-model', 'checkpoint'], family: { within: 'chroma' },
        formats: ['safetensors'], fit: 'native',
      },
      {
        id: 'lora', role: 'lora', kind: 'lora', family: { within: 'chroma' }, fit: 'native',
      },
      {
        id: 'text-encoder', role: 'text-encoder', kind: 'text-encoder', family: { is: 't5-xxl' }, fit: 'native',
        note: 'the T5-XXL encoder (t5xxl_fp16 or the fp8 files)',
      },
      {
        id: 'vae', role: 'vae', kind: 'vae', family: { is: 'flux1' }, fit: 'native',
        note: 'the FLUX.1 autoencoder',
      },
    ],
    requires: [
      { role: 'model', rule: 'model' },
      { role: 'text-encoder', rule: 'text-encoder' },
      { role: 'vae', rule: 'vae' },
    ],
  },
  {
    id: 'strata/qwen3.8-flash-next',
    label: "Strata — Qwen3.8-Flash-Next",
    view: 'llm',
    accepts: [
      {
        id: 'model', role: 'model', kind: 'llm', family: { is: 'qwen3.8-flash-next' }, formats: ['gguf'], fit: 'native',
      },
      {
        id: 'model-qwen3', role: 'model', kind: 'llm', family: { within: 'qwen3' }, formats: ['gguf'],
        fit: 'compatible', note: 'a different Qwen3 model — Strata is tuned for Qwen3.8-Flash-Next',
      },
      {
        id: 'projector', role: 'projector', kind: 'llm-projector', family: { within: 'qwen3' }, fit: 'compatible',
        note: 'optional multimodal projector (mmproj)',
      },
    ],
    requires: [{ role: 'model', rule: 'model' }],
  },
  {
    // Qwen3-TTS (Alibaba Qwen open-weight speech generation: 1.7B VoiceDesign / CustomVoice / Base, 0.6B CustomVoice / Base,
    // plus community Hugging Face fine-tunes and the 12Hz speech tokenizer). Stored as folder models under views/comfyui/tts/qwen3-tts/.
    id: 'sound/qwen3-tts',
    label: 'Sound — Qwen3-TTS',
    view: 'comfyui',
    accepts: [
      {
        id: 'model', role: 'model', kind: 'tts', family: { within: 'qwen3-tts' }, formats: ['folder', 'safetensors'], fit: 'native',
      },
      {
        id: 'tokenizer', role: 'tokenizer', kind: 'audio-encoder', family: { is: 'qwen3-tts-tokenizer' }, formats: ['folder', 'safetensors'], fit: 'native',
        note: 'Qwen3-TTS-Tokenizer-12Hz speech codec',
      },
    ],
    requires: [{ role: 'model', rule: 'model' }],
  },
]

function ruleMatchesKind(rule: TargetRule, kind: Kind): boolean {
  return Array.isArray(rule.kind) ? rule.kind.includes(kind) : rule.kind === kind
}

function ruleMatchesFamily(rule: TargetRule, family: string | null): boolean {
  return 'is' in rule.family ? family === rule.family.is : isWithin(family, rule.family.within)
}

function ruleMatchesFormat(rule: TargetRule, format: Format): boolean {
  return !rule.formats || rule.formats.includes(format)
}

function ruleMatchesPrecision(rule: TargetRule, precision: string | null | undefined): boolean {
  if (!rule.precision || precision == null) return true
  if (rule.precision.deny?.includes(precision)) return false
  if (rule.precision.allow && !rule.precision.allow.includes(precision)) return false
  return true
}

function ruleMatches(
  rule: TargetRule,
  item: { kind: Kind; family: string | null; format: Format; precision?: string | null },
): boolean {
  return ruleMatchesKind(rule, item.kind) && ruleMatchesFamily(rule, item.family) && ruleMatchesFormat(rule, item.format) &&
    ruleMatchesPrecision(rule, item.precision)
}

const FIT_RANK: Record<FitLevel, number> = { native: 2, compatible: 1, incompatible: 0 }

export function fitFor(
  item: { kind: Kind; family: string | null; format: Format; precision?: string | null },
  target: Target,
): Fit {
  let best: { rule: TargetRule; level: FitLevel } | null = null
  for (const rule of target.accepts) {
    if (!ruleMatches(rule, item)) continue
    const level: FitLevel = rule.fit ?? 'native'
    if (!best || FIT_RANK[level] > FIT_RANK[best.level]) best = { rule, level }
  }

  if (best) {
    const reason = best.level === 'native'
      ? `native: ${target.label} accepts ${item.kind} ${item.family ?? '(any family)'} directly`
      : (best.rule.note ?? `compatible with ${target.label}`)
    return { target: target.id, level: best.level, rule: best.rule.id, reason }
  }

  // no rule matched at all — give the most specific reason we can: the format or precision when a rule takes the kind and
  // family (a .gguf where only safetensors loads), else the family, else the kind
  const kindRule = target.accepts.find((r) => ruleMatchesKind(r, item.kind))
  const familyRule = target.accepts.find((r) => ruleMatchesKind(r, item.kind) && ruleMatchesFamily(r, item.family))
  const reason = familyRule && !ruleMatchesFormat(familyRule, item.format)
    ? `${target.label} does not accept ${item.kind} ${item.family ?? '(any family)'} as ${item.format} (expected ${familyRule.formats!.join(' or ')})`
    : familyRule
    ? `${target.label} does not accept ${item.kind} ${item.family ?? '(any family)'} at precision ${item.precision ?? '(unknown)'}`
    : kindRule
    ? `${target.label} does not accept ${item.kind} family ${item.family ?? '(none)'} (expected ${
      'is' in kindRule.family ? kindRule.family.is : `within ${kindRule.family.within}`
    })`
    : `${target.label} does not use ${item.kind}`
  return { target: target.id, level: 'incompatible', reason }
}

export function fitsFor(
  item: { kind: Kind; family: string | null; format: Format; precision?: string | null },
  targets: Target[] = TARGETS,
): Fit[] {
  return targets.map((t) => fitFor(item, t))
}

export function planFor(
  target: Target,
  items: { id: string; name: string; kind: Kind; family: string | null; format: Format }[],
): TargetPlan {
  const rulesById = new Map(target.accepts.map((r) => [r.id, r]))
  const installedFor = (ruleId: string) => {
    const rule = rulesById.get(ruleId)
    return rule ? items.filter((item) => ruleMatches(rule, item)).map((i) => ({ id: i.id, name: i.name })) : []
  }
  const roles = [
    ...(target.requires ?? []).map((req) => ({ role: req.role, rule: req.rule, required: true, installed: installedFor(req.rule) })),
    ...(target.recommends ?? []).map((rec) => ({ role: rec.role, rule: rec.rule, required: false, ...(rec.note ? { note: rec.note } : {}), installed: installedFor(rec.rule) })),
  ]
  const ready = roles.every((r) => !r.required || r.installed.length > 0)
  return { target: target.id, roles, ready }
}

/**
 * The families whose models of `kind` some target takes as compatible where it takes `family` natively (filtering H3 Image
 * LoRAs also finds the H3 video LoRAs its target loads). Without a kind, every kind's. Never `family` itself.
 */
export function compatibleFamilies(family: string, kind?: Kind, targets: Target[] = TARGETS): string[] {
  const found = new Set<string>()
  for (const target of targets) {
    for (const native of target.accepts) {
      if ((native.fit ?? 'native') !== 'native' || (kind && !ruleMatchesKind(native, kind)) || !ruleMatchesFamily(native, family)) continue
      for (const rule of target.accepts) {
        if (rule.fit !== 'compatible' || (rule.role ?? rule.id) !== (native.role ?? native.id) || (kind && !ruleMatchesKind(rule, kind))) continue
        const other = 'is' in rule.family ? rule.family.is : rule.family.within
        if (other !== family) found.add(other)
      }
    }
  }
  return [...found].sort()
}

/** Does a model of this kind and family pass a family filter: within it, or (with `compatible`) within a family compatible with it for its kind. */
export function matchesFamilyFilter(item: { kind: Kind; family: string | null }, family: string, compatible: boolean): boolean {
  if (item.family == null) return false
  if (isWithin(item.family, family)) return true
  return compatible && compatibleFamilies(family, item.kind).some((other) => isWithin(item.family, other))
}
