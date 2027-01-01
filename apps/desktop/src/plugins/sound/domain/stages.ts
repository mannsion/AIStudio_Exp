import type { SoundEngine, SoundEngineMode } from '~/lib/engines/types'
import type { SoundDialogueLineInput } from '../contracts/types'
import { resolveVariant } from './validation'

/**
 * Computes the minimal set of Weightroom manifest stages (`infrastructure/configuration/models/comfyui.json`)
 * required before running a Qwen3-TTS job. When a run explicitly selects a custom Weightroom-installed
 * model path (e.g. a user-downloaded Hugging Face fine-tune), its default official stage is skipped unless
 * that custom path IS the official default path.
 */

function stageNeeded(
  variant: ReturnType<typeof resolveVariant>,
  role: 'custom' | 'design' | 'clone' | 'tokenizer',
  explicitModelPath?: string | null,
): string | null {
  const stage = variant.stages[role]
  if (!stage) return null
  const custom = (explicitModelPath ?? '').trim().replace(/^\/+/, '')
  const official = (variant.defaultModels[role] ?? '').trim().replace(/^\/+/, '')
  if (custom && custom !== official) return null
  return stage
}

export function stagesForGenerate(input: {
  engine: SoundEngine
  variantId?: string | null
  mode: SoundEngineMode
  modelPath?: string | null
  cloneModelPath?: string | null
}): string[] {
  const variant = resolveVariant(input.engine, input.variantId)
  if (input.mode === 'design-clone') {
    const designVariant = resolveVariant(input.engine, '1.7b')
    return [...new Set([
      stageNeeded(designVariant, 'design', input.modelPath),
      stageNeeded(designVariant, 'clone', input.cloneModelPath),
    ].filter((s): s is string => Boolean(s)))]
  }
  const needed = stageNeeded(variant, input.mode, input.modelPath)
  return needed ? [needed] : []
}

export function stagesForDialogue(input: {
  engine: SoundEngine
  defaultVariantId?: string | null
  lines: readonly SoundDialogueLineInput[]
}): string[] {
  const stages = new Set<string>()
  for (const line of input.lines) {
    const variantId = line.mode === 'design' && (line.variant ?? input.defaultVariantId) === '0.6b'
      ? '1.7b'
      : (line.variant ?? input.defaultVariantId)
    const variant = resolveVariant(input.engine, variantId)
    const needed = stageNeeded(variant, line.mode, line.modelPath)
    if (needed) stages.add(needed)
  }
  return [...stages]
}

export function stagesForTokenize(engine: SoundEngine, variantId?: string | null, tokenizerPath?: string | null): string[] {
  const variant = resolveVariant(engine, variantId)
  const needed = stageNeeded(variant, 'tokenizer', tokenizerPath)
  return needed ? [needed] : []
}
