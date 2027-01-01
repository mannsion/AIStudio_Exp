import type { AgentDocs } from './docs'
import { findSection, renderTemplate, sectionKey, type AgentDoc, type TemplateValue } from './format'

/** One section a session has rewritten (`AgentSectionOverride` in lib/agents/overrides.ts, the parts this needs). */
export type SectionOverlay = { doc: string; section: string; text: string }

/**
 * The agent docs a session reads: the effective docs with this session's rewritten sections laid over them. Every
 * reader of a turn's words (prepare, the State refresh, /inspect, the context meter) goes through one overlay, so they
 * agree. Only section text changes; the engines' prompting is read from the effective docs as before.
 */
export function overlayAgentDocs(docs: AgentDocs, changes: readonly SectionOverlay[]): AgentDocs {
  if (!changes.length) return docs
  const byDoc = new Map<string, Map<string, { name: string; text: string }>>()
  for (const change of changes) {
    const sections = byDoc.get(change.doc) ?? new Map<string, { name: string; text: string }>()
    sections.set(sectionKey(change.section), { name: change.section, text: change.text })
    byDoc.set(change.doc, sections)
  }
  const get = (id: string): AgentDoc => {
    const doc = docs.get(id)
    const changed = byDoc.get(id)
    if (!changed) return doc
    const sections = doc.sections.map((section) => {
      const own = changed.get(section.key)
      return own ? { ...section, text: own.text } : section
    })
    for (const [key, own] of changed) {
      if (!sections.some((section) => section.key === key)) sections.push({ name: own.name, key, text: own.text })
    }
    return { ...doc, sections }
  }
  const text = (id: string, section: string) => findSection(get(id), section)?.text ?? ''
  return {
    catalog: docs.catalog,
    policies: docs.policies,
    ids: docs.ids,
    get,
    text,
    render(id: string, section: string, values: Record<string, TemplateValue>) {
      try {
        return renderTemplate(text(id, section), values)
      } catch (error) {
        throw new Error(`Agent doc ${id}.md, ## ${section}: ${error instanceof Error ? error.message : String(error)}`)
      }
    },
    prompting: docs.prompting,
  }
}
