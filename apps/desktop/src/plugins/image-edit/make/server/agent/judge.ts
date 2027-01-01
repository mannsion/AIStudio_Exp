import type { ScratchImageMetadata } from '~/plugins/image-edit/make/contracts/types'
import type { AppCatalog } from '~/lib/catalog/schema'
import { engineRegistry } from '~/lib/engines'
import { flattenLoras, lorasOfParameters, loraListLabel, stepsFromEntries, treeLabel } from '~/lib/image-inference/loras'
import type { ImageSessionStore } from '../session-store'

/**
 * Shared rating mechanics: `parseVerdict` (the judge's JSON answer, src/server/agents/judging, re-exported here), `configLabel` (what an
 * image was made with) and `changesBetween` (what changed between two attempts and what it did to the score), used by
 * `rate.ts`'s rater and `tasks.ts`'s attribution step. The stall gate, goal history and engine-pinned candidate search that
 * used to live here are gone with the judge-driven stall gate.
 */

export { goalKey, parseVerdict, type Verdict } from '~/server/agents/judging'

export type GoalHistoryEntry = { image: string; label: string; score: number; at: number; prompt: string; meta: ScratchImageMetadata }

/** What an image was made with, in a few words: "Krea 2 · krea2/redcraft.safetensors + LoRA a@0.8 + b@0.4 · 8 steps · 832×1216". */
export function configLabel(meta: ScratchImageMetadata, catalog: AppCatalog): string {
  if (meta.origin.by === 'upload') return 'uploaded'
  const p = meta.parameters
  const engine = engineRegistry(catalog).forWorkflow(meta.workflow)?.label ?? meta.workflow
  const name = (value: unknown) => typeof value === 'string' ? value.split('/').pop() : null
  const loras = lorasOfParameters(p).map((entry) => ({ ...entry, name: name(entry.name) ?? entry.name }))
  const label = loraListLabel(loras)
  return [
    engine + (name(p.model) ? ` · ${name(p.model)}` : ''),
    ...(label ? [label] : []),
    ...(typeof p.steps === 'number' ? [`${p.steps} steps`] : []),
    ...(typeof p.width === 'number' && typeof p.height === 'number' ? [`${p.width}×${p.height}`] : []),
  ].join(' · ')
}

/** The setup an image was made with, as the agent and the user name it: "Krea 2 · redcraft.safetensors + base a@0.8". */
export function setupLabel(meta: ScratchImageMetadata, catalog: AppCatalog): string {
  if (meta.origin.by === 'upload') return 'uploaded'
  const engine = engineRegistry(catalog).forWorkflow(meta.workflow)?.label ?? meta.workflow
  const named = typeof meta.parameters.model === 'string' && meta.parameters.model ? meta.parameters.model : typeof meta.parameters.model_gguf === 'string' && meta.parameters.model_gguf ? meta.parameters.model_gguf : ''
  const model = named ? named.split('/').pop() : 'its default model'
  const tree = treeLabel(meta.loraTree ?? stepsFromEntries(lorasOfParameters(meta.parameters)))
  return `${engine} · ${model}${tree ? ` + ${tree}` : ''}`
}

/** A prompt as its phrases (comma-separated tags, sentences), for comparing two prompts. */
function phrases(text: string): string[] {
  return text.split(/,|\n+|(?<=[.!?;])\s+/).map((part) => part.replace(/\s+/g, ' ').replace(/[.!?;]+$/, '').trim()).filter(Boolean)
}

function phraseChanges(before: string, after: string) {
  const key = (phrase: string) => phrase.toLowerCase()
  const old = new Set(phrases(before).map(key))
  const next = new Set(phrases(after).map(key))
  return {
    added: phrases(after).filter((phrase) => !old.has(key(phrase))),
    removed: phrases(before).filter((phrase) => !next.has(key(phrase))),
  }
}

/** Run settings an agent changes between attempts (not the prompt, which is compared by phrase, nor the LoRA stack, reported separately). */
const SETTINGS = ['model', 'vae', 'steps', 'cfg', 'sampler', 'scheduler', 'width', 'height', 'seed', 'clip_layer', 'denoise', 'guidance']

/**
 * How the LoRA stack changed between two attempts: LoRAs added and removed, and each one's effective strength when it
 * moved (a tree's flattened strengths, so a step's strength and a group's shares both show; else the flat parameters).
 */
function loraChanges(before: ScratchImageMetadata, after: ScratchImageMetadata): { lora_added?: string[]; lora_removed?: string[]; lora_reweighted?: string[] } {
  const strengths = (meta: ScratchImageMetadata) => new Map((meta.loraTree ? flattenLoras(meta.loraTree) : lorasOfParameters(meta.parameters)).map((entry) => [entry.name, entry.strength] as const))
  const a = strengths(before)
  const b = strengths(after)
  const added = [...b.keys()].filter((name) => !a.has(name)).map((name) => `${name}@${b.get(name)}`)
  const removed = [...a.keys()].filter((name) => !b.has(name))
  const reweighted = [...b.keys()].filter((name) => a.has(name) && Math.abs(a.get(name)! - b.get(name)!) >= 0.01).map((name) => `${name} ${a.get(name)} → ${b.get(name)}`)
  return { ...(added.length ? { lora_added: added } : {}), ...(removed.length ? { lora_removed: removed } : {}), ...(reweighted.length ? { lora_reweighted: reweighted } : {}) }
}

/** Whether two attempts differ in anything but the seed (changesBetween's result): otherwise a score move is seed noise. */
export function materialChanges(changes: Record<string, unknown>): boolean {
  const settings = (changes.settings ?? {}) as Record<string, unknown>
  return Object.keys(changes).some((key) => key !== 'vs' && key !== 'score' && key !== 'settings') || Object.keys(settings).some((key) => key !== 'seed')
}

/**
 * What changed from one image to another and what it did to the score: the engine and run settings that differ, and the
 * prompt and negative phrases added and removed. This is what lets the agent (and `tasks.ts`'s attribution step) tie a
 * change to its effect.
 */
export function changesBetween(before: GoalHistoryEntry, after: ScratchImageMetadata, score: number, catalog: AppCatalog): Record<string, unknown> {
  const settings: Record<string, string> = {}
  const registry = engineRegistry(catalog)
  const engineBefore = registry.forWorkflow(before.meta.workflow)?.label ?? before.meta.workflow
  const engineAfter = registry.forWorkflow(after.workflow)?.label ?? after.workflow
  if (engineBefore !== engineAfter) settings.engine = `${engineBefore} → ${engineAfter}`
  for (const name of SETTINGS) {
    const a = before.meta.parameters[name]
    const b = after.parameters[name]
    if (a !== b && (a !== undefined || b !== undefined)) settings[name] = `${a ?? 'none'} → ${b ?? 'none'}`
  }
  const prompt = phraseChanges(before.meta.prompt, after.prompt)
  const negative = phraseChanges(String(before.meta.parameters.negative ?? ''), String(after.parameters.negative ?? ''))
  return {
    vs: before.image, score: `${before.score} → ${score} (${score - before.score >= 0 ? '+' : ''}${Math.round((score - before.score) * 10) / 10})`,
    ...(Object.keys(settings).length ? { settings } : {}),
    ...loraChanges(before.meta, after),
    ...(prompt.added.length ? { prompt_added: prompt.added } : {}), ...(prompt.removed.length ? { prompt_removed: prompt.removed } : {}),
    ...(negative.added.length ? { negative_added: negative.added } : {}), ...(negative.removed.length ? { negative_removed: negative.removed } : {}),
  }
}
