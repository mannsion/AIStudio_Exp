import type { ImageModelOption } from '~/lib/image-inference/catalog'
import type { EngineRegistry } from '~/lib/engines'
import type { JsonValue } from '~/server/agents/tools'

/** How the model scout and the image agents describe installed models and LoRAs (shared by both plugins' tools). */

/** Tags a model's page carries that say nothing about what it is for (file-type words, and every engine's own name/family). */
const GENERIC_TAGS = new Set(['base model', 'checkpoint', 'lora', 'model', 'nsfw', 'sfw'])

export function plainTags(registry: EngineRegistry): Set<string> {
  const words = new Set(GENERIC_TAGS)
  for (const engine of registry.all) {
    words.add(engine.id.toLowerCase())
    words.add(engine.label.toLowerCase())
    for (const role of engine.roles) for (const family of role.families) words.add(('is' in family ? family.is : family.within).toLowerCase())
  }
  return words
}

export function optionLine(option: ImageModelOption, plain: Set<string>, extra: Record<string, JsonValue> = {}): Record<string, JsonValue> {
  const tags = (option.tags ?? []).filter((tag) => !plain.has(tag.toLowerCase())).slice(0, 8)
  return { name: option.name, title: option.title, family: option.familyLabel ?? option.family, ...(tags.length ? { made_for: tags } : {}), ...(option.nsfw ? { nsfw: true } : {}), ...extra }
}

/**
 * How well an installed option answers a query: the number of the query's words its name, title, family, trigger words or
 * tags contain (0: none), so "anime portrait cinematic" finds a model tagged anime and portrait, not only one holding the
 * whole phrase. An empty query matches everything.
 */
function relevance(option: ImageModelOption, query: string): number {
  const words = query.toLowerCase().split(/[^a-z0-9]+/).filter((word) => word.length > 1)
  if (!words.length) return 1
  const text = `${option.name} ${option.title} ${option.family ?? ''} ${option.familyLabel ?? ''} ${option.triggerWords.join(' ')} ${(option.tags ?? []).join(' ')}`.toLowerCase()
  return words.filter((word) => text.includes(word)).length
}

/** The options that answer a query, the best answers first (catalog order among equals). */
export const matching = (options: readonly ImageModelOption[], query: string) => options
  .map((option, index) => ({ option, index, score: relevance(option, query) }))
  .filter((item) => item.score > 0)
  .sort((a, b) => b.score - a.score || a.index - b.index)
  .map((item) => item.option)
