import { fieldItems, findSection, listItems, tagItems, type AgentDoc } from '../agent-docs/format'
import type { ImageEngine, ImagePreset, PromptStyle } from '../engines'
import { engineRegistry } from '../engines'
import type { AppCatalog } from '../catalog/schema'

/**
 * How each image engine is prompted, read from its agent docs (the workspace's
 * copies where it has them): the engine doc (`engines/<engine>`: description,
 * sizes, prompt rules every preset shares, edit usage and rules) and its
 * presets (`engines/<engine>/<preset>`; the one named like the engine is its
 * own, for models of no known family). A preset with `## Extends` inherits
 * every section it leaves out; `{{inherited}}` in Rules or tags inserts the
 * parent's. `## Learned rules` holds rules the workspace keeps for the preset's
 * models; they follow the preset's Rules. Plain data, shared by the server (agent turns) and the UI (/config).
 */
export type EngineText = {
  description: string
  settingsHint: string
  /** `extend`: added after an edit's instruction when the edit extends the picture to a new shape (the space around it). */
  editing: { usage: string; rules: string[]; extend: string }
}

export type EnginePrompting = EngineText & {
  definition: ImageEngine
  /** The engine's own preset first, then family presets. */
  presets: ImagePreset[]
}

export type ImagePrompting = Record<string, EnginePrompting>

type RawPreset = {
  id: string; label: string; short?: string; extends: string | null
  families?: string[]; style?: string; qualityTags?: string[]; negativeTags?: string[]
  sampling?: Record<string, string | number>; rules?: string[]; learned?: string[]; example?: string; length?: ImagePreset['length']; about: string
}

const text = (doc: AgentDoc, name: string) => findSection(doc, name)?.text.trim() ?? ''
const optional = <T>(present: boolean, value: () => T): T | undefined => present ? value() : undefined

function rawPreset(id: string, doc: AgentDoc): RawPreset {
  const has = (name: string) => Boolean(findSection(doc, name))
  const length = fieldItems(text(doc, 'Prompt length'))
  const field = (key: string) => length.find(([name]) => name === key)?.[1]
  return {
    id, label: doc.title || id, short: text(doc, 'Short name') || undefined, extends: text(doc, 'Extends') || null, about: doc.intro.trim(),
    families: optional(has('Families'), () => tagItems(text(doc, 'Families'))),
    style: optional(has('Style'), () => text(doc, 'Style')),
    qualityTags: optional(has('Quality tags'), () => tagItems(text(doc, 'Quality tags'))),
    negativeTags: optional(has('Negative tags'), () => tagItems(text(doc, 'Negative tags'))),
    sampling: optional(has('Sampling'), () => Object.fromEntries(fieldItems(text(doc, 'Sampling')).map(([key, value]) => [key, value !== '' && Number.isFinite(Number(value)) ? Number(value) : value]))),
    rules: optional(has('Rules'), () => listItems(text(doc, 'Rules'))),
    learned: optional(has('Learned rules'), () => listItems(text(doc, 'Learned rules'))),
    example: optional(has('Example'), () => text(doc, 'Example')),
    length: optional(has('Prompt length'), () => ({ min: Number(field('min') ?? 0), max: Number(field('max') ?? 0), note: field('note') ?? '' })),
  }
}

/** `{{inherited}}` items replaced by the parent's items. */
function inherit(own: string[] | undefined, parent: string[]): string[] {
  if (!own) return parent
  return own.flatMap((item) => item === '{{inherited}}' ? parent : [item])
}

/** The engine's rules for a preset: those for its style (`## Tag prompt rules`, …), then those for every preset (`## Prompt rules`). */
type EngineRules = (style: PromptStyle) => string[]

function resolvePreset(raw: RawPreset, all: Map<string, RawPreset>, engineRules: EngineRules, seen: string[] = []): ImagePreset {
  const parentRaw = raw.extends ? all.get(raw.extends) : undefined
  if (raw.extends && !parentRaw) throw new Error(`Preset ${raw.id} extends "${raw.extends}", which this engine has no preset for.`)
  if (seen.includes(raw.id)) throw new Error(`Presets extend each other in a loop: ${[...seen, raw.id].join(' → ')}.`)
  // the parent without the engine's shared rules, so they are added once, at the end
  const parent = parentRaw ? resolvePreset(parentRaw, all, () => [], [...seen, raw.id]) : null
  const style = (raw.style ?? parent?.style ?? 'prose') as PromptStyle
  return {
    // the short name is the preset's own (a child line is never called what its parent is)
    id: raw.id, label: raw.label, short: raw.short ?? raw.label, extends: raw.extends, families: raw.families ?? [], style,
    qualityTags: inherit(raw.qualityTags, parent?.qualityTags ?? []),
    negativeTags: inherit(raw.negativeTags, parent?.negativeTags ?? []),
    sampling: raw.sampling ?? parent?.sampling ?? {},
    // a preset's own learned rules follow its rules (a parent's are part of the rules it passes on)
    rules: [...inherit(raw.rules, parent?.rules ?? []), ...(raw.learned ?? []), ...engineRules(style)],
    ...(raw.example ?? parent?.example ? { example: raw.example ?? parent?.example } : {}),
    ...(raw.about || parent?.about ? { about: raw.about || parent?.about } : {}),
    length: raw.length ?? parent?.length ?? { min: 0, max: 0, note: '' },
  }
}

/**
 * Every engine's prompting from its docs. `docs` gives a parsed doc by id (the
 * workspace's copy or the default); `ids` lists the doc ids there are (for
 * finding an engine's presets).
 */
export function imagePrompting(docs: (id: string) => AgentDoc | null, ids: readonly string[], catalog: AppCatalog): ImagePrompting {
  const prompting: ImagePrompting = {}
  for (const engine of engineRegistry(catalog).image) {
    const doc = docs(`engines/${engine.id}`)
    if (!doc) throw new Error(`The agent doc engines/${engine.id}.md is missing.`)
    const raws = new Map<string, RawPreset>()
    for (const id of ids) {
      const match = new RegExp(`^engines/${engine.id}/([a-z0-9][a-z0-9-]*)$`).exec(id)
      const presetDoc = match ? docs(id) : null
      if (match && presetDoc) raws.set(match[1], rawPreset(match[1], presetDoc))
    }
    const own = raws.get(engine.id)
    if (!own) throw new Error(`The engine's own preset engines/${engine.id}/${engine.id}.md is missing.`)
    const STYLE_SECTIONS: Record<PromptStyle, string> = { tags: 'Tag prompt rules', phrases: 'Phrase prompt rules', prose: 'Prose prompt rules' }
    const engineRules: EngineRules = (style) => [...listItems(text(doc, STYLE_SECTIONS[style])), ...listItems(text(doc, 'Prompt rules'))]
    const presets = [own, ...[...raws.values()].filter((raw) => raw !== own).sort((a, b) => a.id.localeCompare(b.id))]
      .map((raw) => resolvePreset(raw, raws, engineRules))
    if (presets[0].families.length) throw new Error(`The engine's own preset (${engine.id}) names no families.`)
    // the engine's own line is named by the engine (app/catalog), never by its preset doc
    presets[0] = { ...presets[0], label: engine.label, short: engine.short }
    prompting[engine.id] = {
      definition: engine,
      description: text(doc, 'Description'),
      settingsHint: text(doc, 'Settings hint'),
      editing: { usage: text(doc, 'Edit usage'), rules: listItems(text(doc, 'Edit rules')), extend: text(doc, 'Edit extend') },
      presets,
    }
  }
  return prompting
}

/** An engine's prompting, or an error naming the doc that is missing. */
export function enginePrompting(prompting: ImagePrompting, engine: string): EnginePrompting {
  const found = prompting[engine]
  if (!found) throw new Error(`No prompting for the image engine "${engine}" (its agent docs are missing).`)
  return found
}

/**
 * The preset for a model, from its family lineage (most specific first, e.g.
 * noobai, illustrious, sdxl): the first family a preset is for wins; models of
 * no known family use the engine's own preset.
 */
export function presetFor(presets: readonly ImagePreset[], lineage: readonly string[]): ImagePreset {
  for (const family of lineage) {
    const preset = presets.find((candidate) => candidate.families.includes(family))
    if (preset) return preset
  }
  return presets[0]
}
