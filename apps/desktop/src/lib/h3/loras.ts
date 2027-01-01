import type { LoraEntry } from '~/lib/image-inference/loras'

/**
 * The anti-burn LoRA: continued clips and faces degrade first, so every chained shot after the first carries it at 0.5. `name` is the `as`
 * name Weightroom gives the file in the stage `stage` of `models/comfyui.json`.
 */
export const ANTI_BURN: LoraEntry & { stage: string } = { name: 'h3_antiburn_universal_v1.safetensors', stage: 'minimax-h3-antiburn', strength: 0.5 }
