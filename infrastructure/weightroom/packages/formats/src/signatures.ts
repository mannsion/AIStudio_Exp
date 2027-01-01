/**
 * Tensor-name signatures and GGUF/safetensors metadata evidence (data; docs/compatibility.md §4).
 * Every signature below was checked against a real file under `/data/aimodels` (header only —
 * see packages/formats/tests/tools/gen-fixtures.ts and tests/fixtures/); the comment on each one
 * names the file. A few needed real-world caveats are called out inline:
 *
 * - **Flux.1 variants share one tensor schema.** `double_blocks.`/`single_blocks.` is identical
 *   across Flux.1 dev/schnell/Kontext/Krea — `diffusion_models/flux1-dev-kontext_fp8_scaled
 *   .safetensors` has the exact same key set as a plain dev checkpoint. The signature can only
 *   assert the generic `flux1` family; the specific child comes from path/Civitai/HF evidence
 *   (lineage-consistent, so the more specific one wins in `classify()`).
 * - **Qwen-Image's VAE is Wan's VAE.** `vae/qwen_image_2.1_vae_bf16.safetensors` and
 *   `vae/wan_2.1_vae.safetensors` have byte-for-byte identical tensor name/shape schemas
 *   (`decoder.head.N.gamma`, `decoder.middle.N.to_qkv.weight`, …). The signature below asserts
 *   `kind: 'vae'` only — never a family — so it never outvotes the real differentiator (path).
 * - **ai-toolkit's `ss_base_model_version` is unreliable.** `loras/flux/kontext/LORA_flux_kontext
 *   _depth_reference_cotrol.safetensors` carries `ss_base_model_version: "sd_1.5"` even though its
 *   tensors are plainly Flux Kontext (`single_transformer_blocks.`, `attn.add_q_proj`). It is kept
 *   as a weak claim (weight 0.5, below a signature's 0.85) specifically because of this file.
 * - **Krea 2 is its own architecture**, not SDXL — see packages/core/src/families.ts.
 */

import type { Claim, Kind, LoraVariant } from '../../core/src/types.ts'
import { FAMILIES } from '../../core/src/families.ts'
import { kindFromGgufArchitecture } from '../../core/src/kinds.ts'

export type TensorEntry = { name: string; dtype?: string; shape?: number[] }

/** Collapses `.<digits>.` block indices so `blocks.0.attn.q` and `blocks.47.attn.q` are one pattern. */
export function normalizeTensorName(name: string): string {
  return name.replace(/\.(\d+)\./g, '.N.')
}

export class TensorIndex {
  readonly names: Set<string>
  readonly patterns: Set<string>
  readonly #shapeByName: Map<string, number[]>

  constructor(tensors: TensorEntry[]) {
    this.names = new Set(tensors.map((t) => t.name))
    this.patterns = new Set(tensors.map((t) => normalizeTensorName(t.name)))
    this.#shapeByName = new Map(tensors.filter((t) => t.shape).map((t) => [t.name, t.shape!]))
  }

  has(pattern: string): boolean {
    return this.patterns.has(pattern)
  }

  hasAny(patterns: string[]): boolean {
    return patterns.some((p) => this.patterns.has(p))
  }

  hasAll(patterns: string[]): boolean {
    return patterns.every((p) => this.patterns.has(p))
  }

  /** Suffix test over normalized patterns — tolerant of a training tool's namespace prefix
   * (`diffusion_model.`, `transformer.`, or none at all all appear in real LoRA exports for the
   * same underlying block path). */
  hasAnySuffix(suffixes: string[]): boolean {
    for (const p of this.patterns) {
      for (const suffix of suffixes) if (p.endsWith(suffix)) return true
    }
    return false
  }

  /** Raw (non-normalized) prefix test, for flat kohya-style underscore names (`lora_unet_double_blocks_0_…`). */
  hasPrefix(prefix: string): boolean {
    for (const n of this.names) if (n.startsWith(prefix)) return true
    return false
  }

  shapeOf(name: string): number[] | undefined {
    return this.#shapeByName.get(name)
  }

  /** The shape of the first tensor whose full name ends with `suffix` (a checkpoint may prefix every name, `net.`, `model.`). */
  shapeOfSuffix(suffix: string): number[] | undefined {
    for (const [name, shape] of this.#shapeByName) if (name.endsWith(suffix)) return shape
    return undefined
  }
}

type SignatureContext = { index: TensorIndex; meta: Record<string, string> }
type SignatureResult = { kind?: Kind; variant?: LoraVariant; family?: string }

type Signature = {
  id: string
  weight: number
  test: (ctx: SignatureContext) => SignatureResult | null
}

const SIGNATURES: Signature[] = [
  // --- Checkpoints (full bundles) --------------------------------------------------------------
  {
    // checkpoints/sdxl/illustrious/hassakuXLIllustrious_v34.safetensors; also pony, krea2(**no**)
    id: 'sdxl-unet',
    weight: 0.85,
    test: ({ index }) => {
      if (index.hasPrefix('model.diffusion_model.label_emb.') && index.hasPrefix('conditioner.embedders.')) {
        return { kind: 'checkpoint', family: 'sdxl' }
      }
      return null
    },
  },
  {
    // standard SD1.5 UNet/checkpoint convention (single text encoder, no pooled label_emb)
    id: 'sd15-unet',
    weight: 0.85,
    test: ({ index }) =>
      index.hasPrefix('model.diffusion_model.input_blocks.') && index.hasPrefix('cond_stage_model.transformer.') &&
        !index.hasPrefix('model.diffusion_model.label_emb.')
        ? { kind: 'checkpoint', family: 'sd15' }
        : null,
  },
  {
    // checkpoints/svd/svd_xt.safetensors
    id: 'svd-checkpoint',
    weight: 0.85,
    test: ({ index }) => index.hasPrefix('conditioner.embedders.0.open_clip.') ? { kind: 'checkpoint', family: 'svd' } : null,
  },
  // --- Krea 2 (own architecture — see families.ts) ----------------------------------------------
  {
    // checkpoints/sdxl/krea2/gonzalomoKrea2_v30.safetensors, checkpoints/flux1.d/getphatKrea2RealityHardcoreV5.safetensors
    // (both in checkpoint layout, read past the prefix), checkpoints/krea2/lustifyNSFWCheckpoint_v10Krea2.safetensors (bare)
    id: 'krea2-dit',
    weight: 0.9,
    test: ({ index }) =>
      index.hasPrefix('txtfusion.') && index.has('blocks.N.attn.qknorm.qnorm.scale')
        ? { kind: 'diffusion-model', family: 'krea2' }
        : null,
  },
  // --- Flux.1 lineage -----------------------------------------------------------------------------
  {
    // checkpoints/chroma/catCollar_v10Bf16.safetensors — Flux-derived, distilled guidance layer is unique to Chroma
    id: 'chroma-dit',
    weight: 0.9,
    test: ({ index }) => index.hasPrefix('distilled_guidance_layer.') ? { kind: 'diffusion-model', family: 'chroma' } : null,
  },
  {
    // checkpoints/flux1.d/picpongPrime_V1_full_bf16.safetensors, diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors
    // (identical schema across dev/schnell/Kontext/Krea — see module note)
    id: 'flux1-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.hasPrefix('double_blocks.') && index.hasPrefix('single_blocks.') && !index.hasPrefix('distilled_guidance_layer.')
        ? { kind: 'diffusion-model', family: 'flux1' }
        : null,
  },
  {
    // diffusion_models/hunyuan3d-dit-v2-mv-fp16.safetensors — Flux-shaped DiT nested under "model.",
    // bundled with an image conditioner ("conditioner.main_image_encoder.") and a VAE submodule
    id: 'hunyuan3d-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.hasPrefix('model.double_blocks.') && (index.hasPrefix('model.cond_in.') || index.hasPrefix('model.latent_in.'))
        ? { kind: 'diffusion-model', family: 'hunyuan3d' }
        : null,
  },
  // --- Wan Video DiT (safetensors and GGUF share the same key schema) --------------------------
  {
    // unet/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors; unet/wan22…Q8H.gguf (general.architecture="wan")
    id: 'wan-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.has('patch_embedding.weight') && index.hasAll(['blocks.N.cross_attn.q.weight', 'blocks.N.ffn.N.weight'])
        ? { kind: 'diffusion-model', family: 'wan' }
        : null,
  },
  // --- MiniMax H3 (Comfy-Org/MiniMax-H3; ComfyUI's UNETLoader detects it by these two projections) -----
  {
    // diffusion_models/minimax_h3_ref2va_*.safetensors (every precision: bf16, int8, fp8, w6a8) — a joint video+audio DiT
    id: 'minimax-h3-dit',
    weight: 0.9,
    test: ({ index }) =>
      index.has('video_patch_proj.weight') && index.has('audio_patch_proj.weight') ? { kind: 'diffusion-model', family: 'minimax-h3' } : null,
  },
  {
    // diffusion_models/minimax_h3_image_pruned_*.safetensors (Comfy-Org/MiniMax-H3-Image: int8 ConvRot, w4a8, bf16) — the H3 DiT
    // without its audio layers: the video patch projection and the text condition projection, no audio patch projection
    id: 'minimax-h3-image-dit',
    weight: 0.9,
    test: ({ index }) =>
      index.has('video_patch_proj.weight') && index.has('condition_proj.weight') && !index.has('audio_patch_proj.weight')
        ? { kind: 'diffusion-model', family: 'minimax-h3-image' }
        : null,
  },
  {
    // vae/minimax_h3_image_vae_fp16.safetensors — the same decoder layout as H3's video VAE at width 1024 (24 blocks), with a
    // 2-D (4-D weight) post_quant_conv where the video VAE's is 3-D (5-D weight) and its decoder 2048 wide. Ahead of the video VAE
    id: 'minimax-h3-image-vae',
    weight: 0.9,
    test: ({ index }) =>
      index.hasAnySuffix(['decoder.transformer_blocks.N.scale1', 'decoder.register_tokens']) && index.shapeOf('post_quant_conv.weight')?.length === 4
        ? { kind: 'vae', family: 'minimax-h3-image' }
        : null,
  },
  {
    // vae/minimax_h3_video_vae*.safetensors — a decoder with transformer blocks (scale1) and register tokens (and a 3-D post_quant_conv)
    id: 'minimax-h3-video-vae',
    weight: 0.9,
    test: ({ index }) =>
      index.hasAnySuffix(['decoder.transformer_blocks.N.scale1', 'decoder.register_tokens']) && index.shapeOf('post_quant_conv.weight')?.length !== 4
        ? { kind: 'vae', family: 'minimax-h3' }
        : null,
  },
  {
    // vae/minimax_h3_audio_vae*.safetensors — the audio decoder (zero-k-bias attention, dec_in_proj)
    id: 'minimax-h3-audio-vae',
    weight: 0.9,
    test: ({ index }) =>
      index.hasAnySuffix(['pre_block.attn.zero_k_bias', 'dec_in_proj.weight']) ? { kind: 'vae', family: 'minimax-h3-audio' } : null,
  },
  // --- Qwen-Image DiT -----------------------------------------------------------------------------
  {
    // checkpoints/qwen-2.1/noctQAnimeUncensoredAnimeMix_v10_fp16.safetensors, diffusion_models/qwen_image_2.1_bf16.safetensors
    id: 'qwen-image-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.has('img_in.weight') && index.has('txt_in.in_layer.weight') &&
        !index.hasAny(['transformer_blocks.N.attn.add_q_proj.weight', 'transformer_blocks.N.img_mod.N.weight'])
        ? { kind: 'diffusion-model', family: 'qwen-image' }
        : null,
  },
  {
    // checkpoints/qwen-edit/qwnImageEdit_v16Fp8Scaled.safetensors — dual-stream joint attention (add_q/k/v_proj)
    id: 'qwen-image-edit-dit',
    weight: 0.86,
    test: ({ index }) =>
      index.hasAny(['transformer_blocks.N.attn.add_q_proj.weight', 'transformer_blocks.N.attn.add_q_proj.bias']) &&
        index.hasAny(['transformer_blocks.N.img_mod.N.weight', 'transformer_blocks.N.img_mod.N.bias'])
        ? { kind: 'diffusion-model', family: 'qwen-image-edit' }
        : null,
  },
  // --- Image engines of 2026-10 (headers read from the pinned files, and ComfyUI's own detection in comfy/model_detection.py,
  // which names the keys each DiT is recognized by). Suffix tests tolerate a checkpoint's name prefix (`net.`, `model.`) ---
  {
    // diffusion_models/moss_image_sft_int8_convrot.safetensors and …_base_… (identical key sets): ComfyUI detects MOSS-Image by
    // shared_block_modulation + layers.0.proj.ffn_up_gate. The text embedder and video embedder names are the model's own
    id: 'moss-image-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['shared_block_modulation.weight']) && index.hasAnySuffix(['layers.N.proj.ffn_up_gate.weight'])
        ? { kind: 'diffusion-model', family: 'moss-image' }
        : null,
  },
  {
    // diffusion_models/flux3-image-klein-int8-convrot.safetensors: ComfyUI detects FLUX 3 by content_mode_blocks.image.0.attn_out
    // and single_stream_modulations.txt.lin (comfy/model_detection.py). No FLUX.1 double_blocks, so the flux1 signature stays silent
    id: 'flux3-klein-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['content_mode_blocks.image.N.attn_out.weight']) && index.hasAnySuffix(['single_stream_modulations.txt.lin.weight'])
        ? { kind: 'diffusion-model', family: 'flux3-klein' }
        : null,
  },
  {
    // Comfy-Org/Fibo-2.0 diffusion_models/fibo2_dev_bf16, fibo2_edit_turbo_bf16 and their int8_convrot files (headers read 2026-10-26):
    // ComfyUI detects Fibo 2.0 by perceiver.latent_queries + layers.0.attention.qkv + final_layer.linear (comfy/model_detection.py).
    // The Perceiver gist layers and the cross_attn_gate of the VLM-injection blocks are its own; Z-Image shares the layers.N.attention.qkv name
    id: 'fibo2-dit',
    weight: 0.86,
    test: ({ index }) =>
      index.hasAnySuffix(['perceiver.latent_queries']) && index.hasAnySuffix(['final_layer.linear.weight']) &&
        index.hasAnySuffix(['layers.N.attention.qkv.weight']) && index.hasAnySuffix(['layers.N.cross_attn_gate'])
        ? { kind: 'diffusion-model', family: 'fibo2' }
        : null,
  },
  {
    // diffusion_models/anima-aesthetic-v1.1.safetensors (model.diffusion_model.-prefixed, so read past it) and anima-base-v1.0
    // (net.-prefixed): the Cosmos-Predict2 blocks plus the LLM adapter, which ComfyUI's detection uses to tell Anima from Cosmos
    id: 'anima-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['blocks.N.mlp.layer1.weight']) && index.hasAnySuffix(['llm_adapter.blocks.N.cross_attn.q_proj.weight'])
        ? { kind: 'diffusion-model', family: 'anima' }
        : null,
  },
  {
    // diffusion_models/z_image_turbo_int8_convrot.safetensors (and z_image_int8_convrot): Lumina 2 keys (cap_embedder.1 with
    // noise_refiner.0). Z-Image's hidden size is 3840 where Lumina 2 is 2304 (comfy/model_detection.py), so only 3840 names the family
    id: 'z-image-dit',
    weight: 0.85,
    test: ({ index, meta }) => {
      if (meta.config) {
        try {
          if (JSON.parse(meta.config)?.transformer?.image_model === 'ming_image') return null
        } catch { /* ignore */ }
      }
      if (index.hasAnySuffix(['__ming_image__'])) return null
      if (!index.hasAnySuffix(['cap_embedder.N.weight']) || !index.hasAnySuffix(['noise_refiner.N.attention.k_norm.weight'])) return null
      const hidden = index.shapeOfSuffix('cap_embedder.1.weight')?.[0]
      return hidden === 3840 ? { kind: 'diffusion-model', family: 'z-image' } : { kind: 'diffusion-model' }
    },
  },
  {
    // model_patches/Z-Image-Turbo-Fun-Controlnet-Union.safetensors: the Fun ControlNet's own blocks (control_layers, control_noise_refiner)
    // and its input projection control_all_x_embedder.2-1 (the name carries a hyphen, so no block index is normalized)
    id: 'z-image-control',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['control_all_x_embedder.2-1.weight']) && index.hasAnySuffix(['control_layers.N.after_proj.weight'])
        ? { kind: 'model-patch', family: 'z-image' }
        : null,
  },
  {
    // diffusion_models/auraflow DiT: safetensor/pony-v7-base.safetensors (model.-prefixed). ComfyUI detects AuraFlow by
    // double_layers.0.attn.w1q and cond_seq_linear. The family is AuraFlow; Pony V7 is its child, named by path or Civitai
    id: 'auraflow-dit',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['double_layers.N.attn.w1q.weight']) && index.hasAnySuffix(['cond_seq_linear.weight'])
        ? { kind: 'diffusion-model', family: 'auraflow' }
        : null,
  },
  {
    // Ideogram 4.6 Dev (ideogram-ai/Ideogram-4.6-dev-Comfy): shares embed_image_indicator + llm_cond_proj with Ideogram 4,
    // plus ref_latent_proj.weight for multi-reference editing (comfy/model_detection.py). Must precede ideogram4-dit
    id: 'ideogram4.6-dit',
    weight: 0.92,
    test: ({ index }) =>
      index.hasAnySuffix(['embed_image_indicator.weight']) && index.hasAnySuffix(['ref_latent_proj.weight'])
        ? { kind: 'diffusion-model', family: 'ideogram4.6' }
        : null,
  },
  {
    // diffusion_models/ideogram4_fp8_scaled.safetensors and its unconditional twin (__metadata__ model_type ideogram4_cond /
    // ideogram4_uncond): ComfyUI detects Ideogram 4 by embed_image_indicator; llm_cond_proj is its conditioning projection
    id: 'ideogram4-dit',
    weight: 0.9,
    test: ({ index }) =>
      index.hasAnySuffix(['embed_image_indicator.weight']) && index.hasAnySuffix(['llm_cond_proj.weight']) &&
        !index.hasAnySuffix(['ref_latent_proj.weight'])
        ? { kind: 'diffusion-model', family: 'ideogram4' }
        : null,
  },
  {
    // Ming-Image 0.2 Design & Design Layer (Comfy-Org/Ming-Image): NextDiT keys plus transformer.image_model === 'ming_image'
    // in __metadata__.config (comfy/model_detection.py). Design Layer uniquely carries cap_pad_token / x_pad_token
    id: 'ming-image-0.2-dit',
    weight: 0.9,
    test: ({ index, meta }) => {
      let imageModel: unknown
      if (meta.config) {
        try { imageModel = JSON.parse(meta.config)?.transformer?.image_model } catch { /* ignore */ }
      }
      if (imageModel !== 'ming_image' && !index.hasAnySuffix(['__ming_image__'])) return null
      return index.hasAnySuffix(['cap_pad_token']) && index.hasAnySuffix(['x_pad_token'])
        ? { kind: 'diffusion-model', family: 'ming-image-0.2-layer' }
        : { kind: 'diffusion-model', family: 'ming-image-0.2' }
    },
  },
  {
    // SenseNova U1.6 8B MoT checkpoint (Comfy-Org/SenseNova-U1): MoT language + visual generation blocks
    id: 'sensenova-u1.6-checkpoint',
    weight: 0.9,
    test: ({ index }) =>
      index.has('language_model.model.layers.N.mlp_mot_gen.down_proj.weight') &&
        index.has('fm_modules.fm_head.conv1.weight')
        ? { kind: 'checkpoint', family: 'sensenova-u1.6' }
        : null,
  },
  {
    // Kandinsky ImageSR 2.0 (kandinskylab/Kandinsky-ImageSR-2.0): baked visual blocks + transformer config metadata
    id: 'kandinsky-imagesr-dit',
    weight: 0.9,
    test: ({ index, meta }) =>
      Boolean(meta['kandinsky-imagesr.transformer_config']) ||
        (index.has('visual_transformer_blocks.N.xattn_bias_table') && index.has('time_embed_table'))
        ? { kind: 'diffusion-model', family: 'kandinsky-imagesr' }
        : null,
  },
  {
    // checkpoints/hidream_o1_image_dev_fp8_scaled.safetensors: one checkpoint of the Qwen3-VL-8B language model and vision tower
    // plus the HiDream patches under `model.` (ComfyUI detects it by t_embedder1 + x_embedder.proj1). Its header says so too
    id: 'hidream-o1-checkpoint',
    weight: 0.9,
    test: ({ index, meta }) =>
      meta.model_type === 'hidream_o1_image' ||
        (index.has('model.t_embedder1.mlp.N.weight') && index.has('model.x_embedder.proj1.weight'))
        ? { kind: 'checkpoint', family: 'hidream-o1' }
        : null,
  },
  // --- LoRA: kind + variant ------------------------------------------------------------------------
  {
    id: 'lora-tensors',
    weight: 0.85,
    test: ({ index }) => {
      const anySuffix = (suffix: string) => {
        for (const n of index.patterns) if (n.endsWith(suffix)) return true
        return false
      }
      const diffusersAB = anySuffix('.lora_A.weight') || anySuffix('.lora_B.weight')
      const kohyaUpDown = anySuffix('.lora_down.weight') || anySuffix('.lora_up.weight')
      if (!diffusersAB && !kohyaUpDown) return null

      let variant: LoraVariant
      if (anySuffix('.hada_w1_a') || anySuffix('.hada_w1_a.weight')) variant = 'loha'
      else if (anySuffix('.lokr_w1') || anySuffix('.lokr_w1.weight')) variant = 'lokr'
      else if (anySuffix('.dora_scale')) variant = 'dora'
      else {
        // conv (LoCon) vs linear (plain LoRA): a lora_down/lora_A tensor with a 4D (conv kernel) shape
        let sawConv = false, sawAny = false
        for (const n of index.names) {
          if (n.endsWith('.lora_down.weight') || n.endsWith('.lora_A.weight')) {
            sawAny = true
            if (index.shapeOf(n)?.length === 4) sawConv = true
          }
        }
        variant = sawAny && sawConv ? 'locon' : 'lora'
      }
      return { kind: 'lora', variant }
    },
  },
  // --- LoRA: family (only meaningful alongside the kind signature above) -----------------------
  {
    // loras/qwen-image-2.1-consistency.safetensors — block path namespaced under "diffusion_model."
    // (ai-toolkit/ComfyUI convention); the suffix test tolerates that, a bare "transformer." prefix,
    // or no prefix at all, since different LoRA training tools namespace the block path differently
    id: 'lora-family-qwen-image',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['img_mlp.gate_up.lora_A.weight', 'img_mlp.gate_up.lora_down.weight']) &&
        !index.hasAnySuffix(['attn.add_q_proj.lora_A.weight', 'attn.add_q_proj.lora_down.weight'])
        ? { family: 'qwen-image' }
        : null,
  },
  {
    // loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors (no prefix at all),
    // loras/qwen-image-edit-2511-multiple-angles-lora.safetensors ("transformer." prefix),
    // loras/2511-AnyPose-*.safetensors ("diffusion_model." prefix) — all three real, different tools
    id: 'lora-family-qwen-image-edit',
    weight: 0.86,
    test: ({ index }) =>
      index.hasAnySuffix(['attn.add_q_proj.lora_A.weight', 'attn.add_q_proj.lora_down.weight']) &&
        !index.hasPrefix('transformer.single_transformer_blocks.')
        ? { family: 'qwen-image-edit' }
        : null,
  },
  {
    // loras/flux/kontext/LORA_flux_kontext_depth_reference_cotrol.safetensors — Flux's own dual+single stream
    id: 'lora-family-flux1-dual-stream',
    weight: 0.85,
    test: ({ index }) =>
      index.hasPrefix('transformer.single_transformer_blocks.') && index.hasPrefix('transformer.transformer_blocks.')
        ? { family: 'flux1' }
        : null,
  },
  {
    // loras/aidmaNSFWunlock-FLUX-V0.2.safetensors, loras/aidmaNSFWunlock-FLUX-PonyStyle-v0.1.safetensors (kohya flat naming)
    id: 'lora-family-flux1-kohya',
    weight: 0.8,
    test: ({ index }) => index.hasPrefix('lora_unet_double_blocks_') ? { family: 'flux1' } : null,
  },
  {
    // standard kohya SDXL convention (documented; no SDXL LoRA file exists under /data/aimodels to verify against)
    id: 'lora-family-sdxl-kohya',
    weight: 0.75,
    test: ({ index }) =>
      index.hasPrefix('lora_unet_input_blocks_') && index.hasPrefix('lora_te1_') && index.hasPrefix('lora_te2_')
        ? { family: 'sdxl' }
        : null,
  },
  {
    // standard kohya SD1.5 convention (one text encoder; documented, not fixture-verified)
    id: 'lora-family-sd15-kohya',
    weight: 0.75,
    test: ({ index }) =>
      index.hasPrefix('lora_unet_input_blocks_') && index.hasPrefix('lora_te_') && !index.hasPrefix('lora_te1_')
        ? { family: 'sd15' }
        : null,
  },
  {
    // SenseNova U1.6 LoRAs (sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors): neo_hf_lora / umm_to_neo_hf conversion order
    id: 'lora-family-sensenova-u1.6',
    weight: 0.86,
    test: ({ index, meta }) =>
      meta.tensor_kind === 'neo_hf_lora' &&
        index.hasAnySuffix(['mlp.down_proj.lora_down.weight', 'mlp.down_proj.lora_A.weight']) &&
        (meta.conversion_order?.includes('umm') || meta.source?.includes('U16'))
        ? { family: 'sensenova-u1.6' }
        : null,
  },
  // --- VAE ------------------------------------------------------------------------------------
  {
    // vae/sdxl_vae.safetensors (quant_conv present, decoder.conv_in in-channels 4) vs vae/ae_flux1_vae_raw_fp32.safetensors (no quant_conv, 16)
    id: 'sd-style-vae',
    weight: 0.85,
    test: ({ index }) => {
      if (!index.has('decoder.conv_in.weight') || !index.has('decoder.mid.attn_1.k.weight')) return null
      const inChannels = index.shapeOf('decoder.conv_in.weight')?.[1]
      if (index.has('quant_conv.weight') && inChannels === 4) return { kind: 'vae', family: 'sdxl' }
      if (!index.has('quant_conv.weight') && inChannels === 16) return { kind: 'vae', family: 'flux1' }
      return { kind: 'vae' } // SD1.5 and other KL-VAEs of this shape: kind only, no confident family
    },
  },
  {
    // Ming-Image 0.2 Ling Mini 2.0 text encoder (connector.layers.N.mlp.down_proj beside Ling MoE language layers)
    id: 'ling-mini-2.0-text-encoder',
    weight: 0.9,
    test: ({ index }) =>
      index.has('connector.layers.N.mlp.down_proj.weight') && index.has('connector.layers.N.self_attn.q_proj.weight')
        ? { kind: 'text-encoder', family: 'ling-mini-2.0' }
        : null,
  },
  {
    // vae/qwen_image_2.1_vae_bf16.safetensors AND vae/wan_2.1_vae.safetensors — byte-identical schema
    // (Qwen-Image reuses Wan's causal VAE); kind only, deliberately no family — see module note
    id: 'wan-style-causal-vae',
    weight: 0.85,
    test: ({ index }) =>
      index.has('decoder.head.N.gamma') && index.has('decoder.middle.N.to_qkv.weight') ? { kind: 'vae' } : null,
  },
  // --- ControlNet (diffusers ControlNetModel) ---------------------------------------------------
  {
    // controlnet/controlnet-union-sdxl-promax.safetensors, controlnet/illustriousXL_tile_v2.5.safetensors
    id: 'diffusers-controlnet',
    weight: 0.85,
    test: ({ index }) => {
      if (!index.has('controlnet_cond_embedding.conv_in.weight') || !index.has('controlnet_mid_block.weight')) return null
      return index.has('add_embedding.linear_1.weight') ? { kind: 'controlnet', family: 'sdxl' } : { kind: 'controlnet' }
    },
  },
  // --- IP-Adapter -------------------------------------------------------------------------------
  {
    // ipadapter/noobIPAMARK1_mark1.safetensors
    id: 'ip-adapter',
    weight: 0.85,
    test: ({ index }) =>
      index.has('image_proj.proj.weight') && index.hasAny(['ip_adapter.N.to_k_ip.weight', 'adapter_modules.N.to_k_ip.weight'])
        ? { kind: 'ipadapter' }
        : null,
  },
  // --- Upscaler (spandrel-style super-resolution nets) ------------------------------------------
  {
    // upscale_models/4xNomos8k_atd_jpg.safetensors
    id: 'upscaler-net',
    weight: 0.8,
    test: ({ index }) => index.has('conv_first.weight') && index.has('conv_last.weight') ? { kind: 'upscaler' } : null,
  },
  // --- Text / vision encoders --------------------------------------------------------------------
  {
    // text_encoders/clip_l.safetensors (hidden 768); bigG's text tower would be 1280 (not locally fixture-verified)
    id: 'clip-text-encoder',
    weight: 0.85,
    test: ({ index }) => {
      if (!index.has('text_model.encoder.layers.N.self_attn.q_proj.weight') || !index.has('text_model.embeddings.token_embedding.weight')) {
        return null
      }
      const hidden = index.shapeOf('text_model.embeddings.token_embedding.weight')?.[1]
      if (hidden === 768) return { kind: 'text-encoder', family: 'clip-l' }
      if (hidden === 1280) return { kind: 'text-encoder', family: 'clip-g' }
      return { kind: 'text-encoder' }
    },
  },
  {
    // clip_vision/CLIP-ViT-bigG-14-laion2B-39B-b160k.safetensors (vision width 1664)
    id: 'clip-vision-encoder',
    weight: 0.85,
    test: ({ index }) => {
      if (!index.has('vision_model.encoder.layers.N.self_attn.q_proj.weight') || !index.has('vision_model.embeddings.patch_embedding.weight')) {
        return null
      }
      const width = index.shapeOf('vision_model.embeddings.patch_embedding.weight')?.[0]
      return width === 1664 ? { kind: 'clip-vision', family: 'clip-g' } : { kind: 'clip-vision' }
    },
  },
  {
    // text_encoders/t5xxl_fp16.safetensors (shared.weight [32128, 4096]: Flux's and Chroma's T5-XXL); the Pile-T5 XL encoder of
    // Pony V7 is the same stack at width 2048 (text_encoder/model.fp16.safetensors, shared.weight [32128, 2048]), which is
    // Pile-T5 XL; a width-2048 T5 of another lineage would read the same. Other widths: kind only
    id: 't5-encoder',
    weight: 0.85,
    test: ({ index }) => {
      if (!index.has('encoder.block.N.layer.N.DenseReluDense.wi_0.weight') || !index.has('shared.weight')) return null
      const hidden = index.shapeOf('shared.weight')?.[1]
      if (hidden === 4096) return { kind: 'text-encoder', family: 't5-xxl' }
      if (hidden === 2048) return { kind: 'text-encoder', family: 'pile-t5-xl' }
      return { kind: 'text-encoder' }
    },
  },
  {
    // text_encoders/qwen3.5_9b_w4a8_gptq.safetensors (MOSS-Image's encoder): the Qwen3.5 hybrid stack (model.language_model.
    // layers with linear_attn.A_log) beside its vision tower. Plain Qwen3 has neither, so its signature above stays silent
    id: 'qwen3.5-text-encoder',
    weight: 0.85,
    test: ({ index }) =>
      index.hasAnySuffix(['linear_attn.A_log']) && index.hasPrefix('model.visual.')
        ? { kind: 'text-encoder', family: 'qwen3.5' }
        : null,
  },
  {
    // vae/flux2-vae.safetensors and vae/flux2-vae_small.safetensors (Klein, MOSS-Image and Ideogram 4 share the FLUX.2 VAE):
    // 32 latent channels with a BatchNorm on the latents (bn.running_mean), which the FLUX.1 VAE does not have
    id: 'flux2-vae',
    weight: 0.85,
    test: ({ index }) =>
      index.has('bn.running_mean') && index.shapeOf('decoder.conv_in.weight')?.[1] === 32 ? { kind: 'vae', family: 'flux2' } : null,
  },
  {
    // text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors (qkv bias, no qk-norm) vs
    // text_encoders/qwen3vl_8b_bf16.safetensors (qk-norm, no qkv bias) — both decoder-style LLM text encoders
    id: 'qwen-vl-text-encoder',
    weight: 0.85,
    test: ({ index }) => {
      if (!index.has('model.layers.N.self_attn.q_proj.weight') || !index.has('model.embed_tokens.weight')) return null
      if (index.has('model.layers.N.self_attn.q_norm.weight') && index.has('model.layers.N.self_attn.k_norm.weight')) {
        return { kind: 'text-encoder', family: 'qwen3' }
      }
      if (index.hasAny(['model.layers.N.self_attn.q_proj.bias', 'model.layers.N.self_attn.k_proj.bias'])) {
        return { kind: 'text-encoder', family: 'qwen2.5-vl' }
      }
      return { kind: 'text-encoder' }
    },
  },
  {
    // text_encoders/qwen3vl_32b_nvfp4_awq.safetensors (MiniMax H3's encoder): the 32B Qwen3-VL (hidden 5120) with its
    // visual tower. Above the generic Qwen signature and every card's family, so a repo that ships it beside H3's
    // own files (whose card says minimax-h3) never makes it an H3 model.
    id: 'qwen3-vl-32b-text-encoder',
    weight: 0.9,
    test: ({ index }) => {
      if (!index.has('model.layers.N.self_attn.q_proj.weight') || !index.has('model.embed_tokens.weight')) return null
      if (!index.hasPrefix('visual.') && !index.hasPrefix('model.visual.')) return null
      const hidden = index.shapeOf('model.embed_tokens.weight')?.[1]
      return hidden === 5120 ? { kind: 'text-encoder', family: 'qwen3-vl-32b' } : null
    },
  },
  // --- Qwen3-TTS (checked against live HF headers 2026-11-27: 1.7B/0.6B CustomVoice, VoiceDesign, Base, Tokenizer-12Hz) ---
  {
    id: 'qwen3-tts-base',
    weight: 0.9,
    test: ({ index }) => {
      if (index.hasPrefix('talker.code_predictor.') && index.hasPrefix('speaker_encoder.')) {
        return { kind: 'tts', family: 'qwen3-tts-base' }
      }
      return null
    },
  },
  {
    id: 'qwen3-tts',
    weight: 0.85,
    test: ({ index }) => {
      if (index.hasPrefix('talker.code_predictor.') && !index.hasPrefix('speaker_encoder.')) {
        return { kind: 'tts', family: 'qwen3-tts' }
      }
      return null
    },
  },
  {
    id: 'qwen3-tts-tokenizer-12hz',
    weight: 0.9,
    test: ({ index }) => {
      if (index.hasPrefix('decoder.decoder.') && index.hasPrefix('decoder.upsample.')) {
        return { kind: 'audio-encoder', family: 'qwen3-tts-tokenizer' }
      }
      return null
    },
  },
]

/** ComfyUI's checkpoint layout puts the denoiser under this prefix (beside `first_stage_model.`/`vae.` and the text encoders). */
const CHECKPOINT_DENOISER = 'model.diffusion_model.'
/** Every part a checkpoint bundles: its denoiser, VAE and text encoders. */
const CHECKPOINT_PARTS = [CHECKPOINT_DENOISER, 'first_stage_model.', 'vae.', 'cond_stage_model.', 'conditioner.', 'text_encoders.']
const DENOISER_ONLY: Claim = { attr: 'kind', value: 'diffusion-model', from: 'signature:denoiser-only', weight: 0.95 }

export function claimsFromTensorSignatures(tensors: TensorEntry[], meta: Record<string, string> = {}): Claim[] {
  // A file in checkpoint layout holding only the denoiser — no VAE, no text encoder — loads as a diffusion model
  // (UNETLoader, diffusion_models/), whatever its source calls it: Civitai lists many such fp8 Flux and Krea 2 files
  // as "Checkpoint". Its block names, once the prefix is off, are the bare DiT schema the signatures below describe.
  const weights = tensors.filter((t) => !isSidecarTensor(t.name))
  const denoiserOnly = weights.length > 0 && weights.every((t) => t.name.startsWith(CHECKPOINT_DENOISER))
  const indexes = [new TensorIndex(tensors)]
  if (denoiserOnly) indexes.push(new TensorIndex(weights.map((t) => ({ ...t, name: t.name.slice(CHECKPOINT_DENOISER.length) }))))
  const claims: Claim[] = denoiserOnly ? [DENOISER_ONLY] : []
  const fired = new Set<string>()
  let bareDenoiser = false
  for (const index of indexes) {
    for (const sig of SIGNATURES) {
      if (fired.has(sig.id)) continue
      const result = sig.test({ index, meta })
      if (!result) continue
      fired.add(sig.id)
      if (index === indexes[0] && result.kind === 'diffusion-model') bareDenoiser = true
      if (result.kind) claims.push({ attr: 'kind', value: result.kind, from: `signature:${sig.id}`, weight: sig.weight })
      if (result.family) claims.push({ attr: 'family', value: result.family, from: `signature:${sig.id}`, weight: sig.weight })
      if (result.variant) claims.push({ attr: 'variant', value: result.variant, from: `signature:${sig.id}`, weight: sig.weight })
    }
  }
  // The same denoiser saved bare, under its own block names with none of a checkpoint's parts beside it, is just as
  // much a diffusion model whatever its source calls it (Civitai's bare fp8 Krea 2 "Checkpoint" files).
  if (!denoiserOnly && bareDenoiser && !weights.some((t) => CHECKPOINT_PARTS.some((part) => t.name.startsWith(part)))) claims.unshift(DENOISER_ONLY)
  return claims
}

/** Quantization bookkeeping beside the weights (ComfyUI scaled fp8, bitsandbytes), not model structure. */
export function isSidecarTensor(name: string): boolean {
  // `.comfy_quant` (U8): ComfyUI's per-layer quantization marker in INT8 ConvRot files; a merge may save it bare beside
  // prefixed weights (PornMaster Moss), so it must never count as a part of the file's layout
  return name === 'scaled_fp8' || name.endsWith('.scale_weight') || name.endsWith('.scale_input') ||
    name.endsWith('.absmax') || name.endsWith('.quant_map') || name.endsWith('.quant_state.bitsandbytes__nf4') || name.endsWith('.comfy_quant')
}

// --- Safetensors __metadata__ evidence ---------------------------------------------------------

/**
 * `modelspec.architecture` strings, confirmed from real `__metadata__` in the user's library:
 * `checkpoints/sdxl/pony/autismmixSDXL_autismmixPony.safetensors` → `"stable-diffusion-xl-v1-base"`,
 * `checkpoints/flux1.d/picpongPrime_V1_full_bf16.safetensors` → `"flux-1-dev"`,
 * `loras/aidmaNSFWunlock-FLUX-V0.2.safetensors` → `"flux-1-dev/lora"`,
 * `checkpoints/chroma/catCollar_v10Bf16.safetensors` → `"Chroma1"` (compared lowercase).
 */
const MODELSPEC_ARCHITECTURE: Record<string, string> = {
  'stable-diffusion-xl-v1-base': 'sdxl',
  'stable-diffusion-v1': 'sd15',
  'flux-1-dev': 'flux1-dev',
  'flux-1-dev/lora': 'flux1-dev',
  'flux-1-schnell': 'flux1-schnell',
  'chroma1': 'chroma',
}

/**
 * ai-toolkit's `ss_base_model_version`, confirmed real values: `"krea2"` (both
 * `checkpoints/sdxl/krea2/gonzalomoKrea2_v30.safetensors` and the misfiled
 * `checkpoints/flux1.d/getphatKrea2RealityHardcoreV5.safetensors`), `"qwen_image_2"`
 * (`loras/qwen-image-2.1-consistency.safetensors`), `"qwen_image"` (`loras/2511-AnyPose-*.safetensors`),
 * `"flux1"` (the aidmaNSFWunlock loras — kept at low weight: it's only ever this generic, never
 * the specific variant). Kept at a low weight (0.5, below a tensor signature's 0.85): the one
 * `"sd_1.5"` value found (`loras/flux/kontext/LORA_flux_kontext_depth_reference_cotrol.safetensors`)
 * is simply wrong for that file — its tensors are plainly Flux Kontext.
 */
const SS_BASE_MODEL_VERSION: Record<string, string> = {
  'flux1': 'flux1',
  'krea2': 'krea2',
  'qwen_image': 'qwen-image',
  'qwen_image_2': 'qwen-image-2.1',
  'sd_1.5': 'sd15',
  'sdxl': 'sdxl',
}

/** `256..4096`, divisible by 8 — the same bounds `core/src/sizes.ts`'s `statedSizes` applies to parsed text. */
function validSide(side: number): boolean {
  return Number.isFinite(side) && side >= 256 && side <= 4096 && side % 8 === 0
}

/** `modelspec.resolution` (`"1024x1024"`, `"1024*1024"`) and kohya's `ss_resolution` (`"(1024, 1024)"`, `"[1024, 1024]"`, `"1024,1024"`) → a `size` claim. */
function claimsFromResolutionMetadata(meta: Record<string, string>): Claim[] {
  const claims: Claim[] = []
  const modelspec = meta['modelspec.resolution']
  if (modelspec) {
    const match = modelspec.match(/^(\d+)\s*[x*]\s*(\d+)$/i)
    if (match && validSide(Number(match[1])) && validSide(Number(match[2]))) {
      claims.push({ attr: 'size', value: `${match[1]}x${match[2]}`, from: `metadata:modelspec.resolution=${modelspec}`, weight: 0.6 })
    }
  }
  const kohya = meta['ss_resolution']
  if (kohya) {
    const match = kohya.match(/^[([]?\s*(\d+)\s*,\s*(\d+)\s*[)\]]?$/)
    if (match && validSide(Number(match[1])) && validSide(Number(match[2]))) {
      claims.push({ attr: 'size', value: `${match[1]}x${match[2]}`, from: `metadata:ss_resolution=${kohya}`, weight: 0.5 })
    }
  }
  return claims
}

export function claimsFromSafetensorsMetadata(meta: Record<string, string>): Claim[] {
  const claims: Claim[] = []
  const arch = meta['modelspec.architecture']
  if (arch) {
    const family = MODELSPEC_ARCHITECTURE[arch.toLowerCase()]
    if (family) claims.push({ attr: 'family', value: family, from: `metadata:modelspec.architecture=${arch}`, weight: 0.75 })
  }
  // H3 and H3 Image LoRAs have the same tensors, so only the trainer's own label tells them apart; it outweighs a Civitai base model
  for (const key of ['modelspec.architecture', 'ss_architecture']) {
    const value = meta[key]?.toLowerCase()
    if (value === 'minimax-h3-image/lora' || value === 'minimaxh3image') {
      claims.push({ attr: 'family', value: 'minimax-h3-image', from: `metadata:${key}=${meta[key]}`, weight: 0.85 })
    }
  }
  const ssVersion = meta['ss_base_model_version']
  if (ssVersion) {
    const family = SS_BASE_MODEL_VERSION[ssVersion.toLowerCase()]
    if (family) claims.push({ attr: 'family', value: family, from: `metadata:ss_base_model_version=${ssVersion}`, weight: 0.5 })
  }
  claims.push(...claimsFromResolutionMetadata(meta))
  return claims
}

// --- Prediction keys (ComfyUI's checkpoint loader, comfy/supported_models.py: `elif "v_pred" in state_dict` / `if "ztsnr"`) ---

/**
 * The prediction type a checkpoint was trained with, from the two keys ComfyUI reads: a top-level `v_pred` tensor makes it
 * v-prediction, and `ztsnr` beside it sets zero-terminal SNR (ComfyUI sets zsnr only in that branch, so a lone `ztsnr` does
 * nothing). `predictionKeys` is whether `v_pred` is present at all: a model Weightroom marked v-prediction by its name needs
 * the explicit switch exactly when it is false. Pure; the inspector attaches the result to a safetensors inspection.
 */
export function predictionFromTensors(tensors: TensorEntry[]): { prediction: 'v' | 'eps'; zsnr: boolean; predictionKeys: boolean } {
  const names = new Set(tensors.map((t) => t.name))
  const predictionKeys = names.has('v_pred')
  return { prediction: predictionKeys ? 'v' : 'eps', zsnr: predictionKeys && names.has('ztsnr'), predictionKeys }
}

// --- GGUF evidence ------------------------------------------------------------------------------

/**
 * `general.architecture` → family, via core's `FAMILIES[].aliases.ggufArchitecture`. Confirmed
 * real value: `unet/wan22EnhancedNSFWSVICamera_nsfwFASTMOVEV2Q8H.gguf` → `"wan"`. `qwen3`/`qwen3moe`
 * are llama.cpp's documented architecture ids, not locally fixture-verified (see families.ts).
 * Kind follows the matched family's modality: `text` → `llm`, anything else → `diffusion-model`
 * (a non-text GGUF in this library is always a ComfyUI-GGUF-quantized DiT/UNet, never a full
 * bundle) — `general.architecture` alone is not reliable enough to assume `llm` unconditionally.
 */
export function claimsFromGgufArchitecture(architecture: string): Claim[] {
  // an architecture that is a kind by itself (llama.cpp's `clip` in every mmproj projector), whatever the model family
  const ownKind = kindFromGgufArchitecture(architecture)
  if (ownKind) return [{ attr: 'kind', value: ownKind, from: `gguf:general.architecture=${architecture}`, weight: 0.95 }]
  const lower = architecture.toLowerCase()
  for (const family of FAMILIES) {
    if (family.aliases.ggufArchitecture?.some((a) => a.toLowerCase() === lower)) {
      const kind: Kind = family.modality === 'text' ? 'llm' : 'diffusion-model'
      return [
        { attr: 'family', value: family.id, from: `gguf:general.architecture=${architecture}`, weight: 0.95 },
        { attr: 'kind', value: kind, from: `gguf:general.architecture=${architecture}`, weight: 0.95 },
      ]
    }
  }
  return []
}

// --- Precision labels (data tables for the formats/inspect precision summary) ------------------

/** Per-tensor ggml type id → normalized label. Only 0/1/8/30 are confirmed against a real file
 * here (`unet/wan22…Q8H.gguf`); the rest are llama.cpp's stable, public `ggml_type` enum. */
export const GGML_TENSOR_TYPE_LABEL: Record<number, string> = {
  0: 'f32',
  1: 'f16',
  2: 'q4_0',
  3: 'q4_1',
  6: 'q5_0',
  7: 'q5_1',
  8: 'q8_0',
  9: 'q8_1',
  10: 'q2_k',
  11: 'q3_k',
  12: 'q4_k',
  13: 'q5_k',
  14: 'q6_k',
  15: 'q8_k',
  16: 'iq2_xxs',
  17: 'iq2_xs',
  18: 'iq3_xxs',
  19: 'iq1_s',
  20: 'iq4_nl',
  21: 'iq3_s',
  22: 'iq2_s',
  23: 'iq4_xs',
  24: 'i8',
  25: 'i16',
  26: 'i32',
  27: 'i64',
  28: 'f64',
  29: 'iq1_m',
  30: 'bf16',
  34: 'tq1_0',
  35: 'tq2_0',
}

/** `general.file_type` (ggml_ftype) → the canonical file-level quantization label llama.cpp tools
 * print (e.g. "Q8_0", "Q4_K_M"). Confirmed real value: 7 → "Q8_0"
 * (`unet/wan22EnhancedNSFWSVICamera_nsfwFASTMOVEV2Q8H.gguf`, filename says "Q8H" = Q8_0, file_type=7). */
export const GGUF_FILE_TYPE_LABEL: Record<number, string> = {
  0: 'F32',
  1: 'F16',
  2: 'Q4_0',
  3: 'Q4_1',
  7: 'Q8_0',
  8: 'Q5_0',
  9: 'Q5_1',
  10: 'Q2_K',
  11: 'Q3_K_S',
  12: 'Q3_K_M',
  13: 'Q3_K_L',
  14: 'Q4_K_S',
  15: 'Q4_K_M',
  16: 'Q5_K_S',
  17: 'Q5_K_M',
  18: 'Q6_K',
  19: 'IQ2_XXS',
  20: 'IQ2_XS',
  21: 'Q2_K_S',
  22: 'IQ3_XS',
  23: 'IQ3_XXS',
  24: 'IQ1_S',
  25: 'IQ4_NL',
  26: 'IQ3_S',
  27: 'IQ3_M',
  28: 'IQ2_S',
  29: 'IQ2_M',
  30: 'IQ4_XS',
  34: 'BF16',
}

/** Safetensors dtype string (as read from the header) → normalized precision label. */
export function normalizeSafetensorsDtype(dtype: string): string {
  switch (dtype.toUpperCase()) {
    case 'BF16':
      return 'bf16'
    case 'F16':
      return 'fp16'
    case 'F32':
      return 'fp32'
    case 'F64':
      return 'fp64'
    case 'F8_E4M3':
      return 'fp8-e4m3fn'
    case 'F8_E5M2':
      return 'fp8-e5m2'
    case 'I8':
      return 'int8'
    case 'I16':
      return 'int16'
    case 'I32':
      return 'int32'
    case 'I64':
      return 'int64'
    case 'U8':
      return 'uint8' // nf4 is detected separately, from __metadata__/tensor name markers (see inspect.ts)
    case 'BOOL':
      return 'bool'
    default:
      return dtype.toLowerCase()
  }
}
