import { agentDocSpec } from '~/lib/agent-docs/catalog'
import { parseAgentDoc, renderTemplate, sectionKey } from '~/lib/agent-docs/format'
import type { SettingsDocument, SettingsJson } from '~/lib/settings-engine/types'
import type { AppCatalog } from '~/lib/catalog/schema'

export type JsonValue = SettingsJson
export type JsonKind = 'null' | 'boolean' | 'number' | 'string' | 'array' | 'object'

export function jsonKind(value: JsonValue): JsonKind {
  return value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value as JsonKind
}

export function emptyJsonValue(kind: JsonKind): JsonValue {
  return { null: null, boolean: false, number: 0, string: '', array: [], object: {} }[kind]
}

export function settingPresentation(document: Pick<SettingsDocument, 'id' | 'kind' | 'value'>, catalog: AppCatalog) {
  const known: Record<string, [string, string]> = {
    'app/settings': ['Application settings', 'Application'],
    'app/ui': ['Interface and layout', 'Application'],
    'app/plugins': ['Installed plugins', 'Application'],
    'app/catalog': ['Providers, engines and tools', 'Application'],
    'app/policies': ['Application policies', 'Application'],
    'app/startup': ['Setup requirements', 'Application'],
    'app/conductor': ['Conductor policies and instructions', 'Application'],
    'app/services': ['Service connections and devices', 'Application'],
    'workspace/settings': ['Workspace settings', 'Workspace defaults'],
    'workspace/creation': ['Creation defaults', 'Workspace defaults'],
    'workspace/image-learning': ['Learned image rules', 'Workspace defaults'],
  }
  if (Object.hasOwn(known, document.id)) return { title: known[document.id][0], group: known[document.id][1] }
  const agentId = document.id.startsWith('agents/') ? document.id.slice(7) : ''
  const parsed = document.kind === 'markdown' && typeof document.value === 'string' ? parseAgentDoc(document.value) : null
  return { title: parsed?.title || document.id.split('/').at(-1) || document.id, group: agentId ? agentDocSpec(agentId, catalog)?.group ?? 'Agent documents' : 'Other settings' }
}

export function agentSettingSections(id: string, catalog: AppCatalog) {
  return id.startsWith('agents/') ? agentDocSpec(id.slice(7), catalog)?.sections ?? [] : []
}

export function settingTemplateVariables(id: string, catalog: AppCatalog): { name: string; description: string; sections: string[] }[] {
  const variables = new Map<string, { name: string; description: string; sections: string[] }>()
  for (const section of agentSettingSections(id, catalog)) {
    for (const [name, description] of Object.entries(section.values ?? {})) {
      const previous = variables.get(name)
      if (previous) previous.sections.push(section.name)
      else variables.set(name, { name, description, sections: [section.name] })
    }
  }
  return [...variables.values()]
}

/** Uses the same template interpreter as agent turns, only with explicit preview samples. */
export function previewMarkdown(id: string, source: string, samples: Record<string, string>, useSamples: boolean, catalog: AppCatalog): string {
  if (!useSamples) return source
  const doc = parseAgentDoc(source)
  const specs = agentSettingSections(id, catalog)
  const sections = doc.sections.map((section) => {
    const spec = specs.find((item) => sectionKey(item.name) === section.key)
    const values = Object.fromEntries(Object.keys(spec?.values ?? {}).map((name) => [name, samples[name] ?? '']))
    const text = spec?.kind === 'template' ? renderTemplate(section.text, values) : section.text
    return `## ${section.name}\n${text}`
  })
  return [doc.title ? `# ${doc.title}` : '', doc.intro, ...sections].filter(Boolean).join('\n\n')
}

/** Add an object property without invoking inherited keys such as __proto__. */
export function addJsonProperty(value: { [key: string]: JsonValue }, key: string, kind: JsonKind) {
  if (!key.trim()) throw new Error('Enter a property name.')
  if (Object.hasOwn(value, key)) throw new Error('That property already exists.')
  return { ...value, [key]: emptyJsonValue(kind) }
}
