import type { AppCatalog } from '../catalog/schema'
import { engineRegistry } from '../engines'
import { pluginAgentDocs } from '~/plugins/registry/agent-docs'
import { pluginManifests } from '~/plugins/registry/manifests'
import { checkTemplate, fieldItems, findSection, listItems, parseAgentDoc, sectionKey, tagItems } from './format'
import { CORE_AGENT_DOCS, ENGINE_DOC, PRESET_DOC, SOUND_ENGINE_DOC } from './specs'

/**
 * Every agent doc the app reads, and what each holds. The defaults are Markdown
 * files seeded from defaultSettings/agents/ (`<id>.md`) into the global store;
 * each workspace can override a document through the settings engine. The app supplies the
 * values a template section may use; the contracts (src/lib/agent-docs/specs.ts and the plugins'
 * contracts/agent-docs.ts) ship with the code and are checked when a doc is saved.
 */
export type SectionKind = 'template' | 'text' | 'list' | 'tags' | 'fields'

export type SectionSpec = {
  name: string
  kind: SectionKind
  required?: boolean
  /** Parsed and kept when present (a customized doc that still has it stays valid) but never required, shown or offered to add: a section the app no longer reads. */
  retired?: boolean
  /** What the section is for, in a sentence (the editor shows it). */
  help: string
  /** Template values the app supplies, with what each holds. */
  values?: Record<string, string>
  /** The only texts the section may hold (a preset's Style); the editor offers them as a choice. */
  choices?: readonly string[]
}

export type AgentDocGroup = 'Agents' | 'Tools' | 'Engines' | 'Presets' | 'Shared'

export type AgentDocSpec = { group: AgentDocGroup; sections: SectionSpec[] }

const fixed: Readonly<Record<string, AgentDocSpec>> = { ...CORE_AGENT_DOCS, ...pluginAgentDocs }

/** The contract of an agent document: fixed documents, each catalog engine's own and its presets. */
export function agentDocSpec(id: string, catalog: AppCatalog): AgentDocSpec | null {
  if (Object.hasOwn(fixed, id)) return fixed[id]
  const [folder, engine, preset, ...rest] = id.split('/')
  if (folder !== 'engines' || rest.length) return null
  const registry = engineRegistry(catalog)
  const isSound = registry.sound.some((item) => item.id === engine)
    || pluginManifests.some((plugin) => plugin.engines?.some((item) => item.runtime === 'engine-sound' && item.id === engine))
  if (isSound) return preset === undefined ? SOUND_ENGINE_DOC : null
  if (!registry.image.some((item) => item.id === engine)) return null
  if (preset === undefined) return ENGINE_DOC
  return /^[a-z0-9][a-z0-9-]*$/.test(preset) ? PRESET_DOC : null
}

/** The agent documents every installation needs (presets are optional additions); plugin engines included. */
export function requiredAgentDocIds(catalog: AppCatalog): string[] {
  const registry = engineRegistry(catalog)
  return [...Object.keys(fixed), ...registry.image.map((engine) => `engines/${engine.id}`), ...registry.sound.map((engine) => `engines/${engine.id}`)]
}
/** Problems that keep a doc from being saved; empty when it is fine. */
export function validateAgentDoc(id: string, text: string, catalog: AppCatalog): string[] {
  const spec = agentDocSpec(id, catalog)
  if (!spec) return [`"${id}" is not an agent doc the app reads.`]
  const doc = parseAgentDoc(text)
  const problems: string[] = []
  const known = new Map(spec.sections.map((section) => [sectionKey(section.name), section]))
  const seen = new Set<string>()
  for (const section of doc.sections) {
    if (seen.has(section.key)) problems.push(`## ${section.name} appears twice.`)
    seen.add(section.key)
    const sectionSpec = known.get(section.key)
    if (!sectionSpec) {
      problems.push(`## ${section.name} is not a section of this doc (${spec.sections.map((item) => item.name).join(', ')}).`)
      continue
    }
    if (sectionSpec.kind === 'template') for (const problem of checkTemplate(section.text, Object.keys(sectionSpec.values ?? {}))) problems.push(`## ${section.name}: ${problem}`)
  }
  // A section left out reads from the default; one kept but emptied is a mistake.
  for (const section of spec.sections) {
    const own = findSection(doc, section.name)
    if (section.required && own && !own.text) problems.push(`## ${section.name} is empty (delete the heading to use the default's).`)
  }
  for (const section of spec.sections) {
    const text = section.choices ? findSection(doc, section.name)?.text.trim() : undefined
    if (text !== undefined && !section.choices!.includes(text)) problems.push(`## ${section.name} is one of: ${section.choices!.join(', ')}${section.required ? '' : ' (or leave the section out)'}.`)
  }
  if (spec.group === 'Presets') {
    const extended = Boolean(findSection(doc, 'Extends')?.text.trim())
    for (const name of ['Quality tags', 'Negative tags']) {
      if (!extended && tagItems(findSection(doc, name)?.text ?? '').includes('{{inherited}}')) problems.push(`## ${name}: {{inherited}} needs ## Extends.`)
    }
    if (!extended && listItems(findSection(doc, 'Rules')?.text ?? '').includes('{{inherited}}')) problems.push('## Rules: {{inherited}} needs ## Extends.')
    for (const [key, value] of fieldItems(findSection(doc, 'Prompt length')?.text ?? '')) {
      if ((key === 'min' || key === 'max') && !Number.isFinite(Number(value))) problems.push(`## Prompt length: ${key} is a number.`)
    }
  }
  return problems
}
