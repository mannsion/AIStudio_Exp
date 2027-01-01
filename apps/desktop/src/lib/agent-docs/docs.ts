import { imagePrompting, type ImagePrompting } from '../image-inference/prompting'
import type { AppCatalog } from '../catalog/schema'
import type { AppPolicies } from '../policies/schema'
import { findSection, parseAgentDoc, renderTemplate, type AgentDoc, type TemplateValue } from './format'

/**
 * The agent docs in effect for one turn (each the workspace's copy or the
 * default), parsed once: sections as text, templates rendered with values, and
 * the image engines' prompting built from them. Plain and synchronous once
 * loaded (src/server/agent-docs/store.ts loads the texts).
 */
export type AgentDocs = {
  catalog: AppCatalog
  policies: AppPolicies
  ids: readonly string[]
  get(id: string): AgentDoc
  /** A section's text ('' when the doc leaves it out). */
  text(id: string, section: string): string
  /** A template section, rendered; errors name the doc and section. */
  render(id: string, section: string, values: Record<string, TemplateValue>): string
  prompting: ImagePrompting
}

/**
 * `texts` are the docs in effect; `defaults` the default docs. A section a workspace copy leaves
 * out (e.g. one an app update added after the copy was saved) is read from the default instead.
 */
export function createAgentDocs(texts: Readonly<Record<string, string>>, catalog: AppCatalog, policies: AppPolicies, defaults: Readonly<Record<string, string>> = {}): AgentDocs {
  const fallbacks = new Map(Object.entries(defaults).map(([id, text]) => [id, parseAgentDoc(text)]))
  const parsed = new Map(Object.entries(texts).map(([id, text]) => {
    const doc = parseAgentDoc(text)
    const fallback = fallbacks.get(id)
    const missing = fallback ? fallback.sections.filter((section) => !doc.sections.some((own) => own.key === section.key)) : []
    return [id, missing.length ? { ...doc, sections: [...doc.sections, ...missing] } : doc]
  }))
  const find = (id: string) => parsed.get(id) ?? null
  const get = (id: string) => {
    const doc = find(id)
    if (!doc) throw new Error(`The agent doc ${id}.md is missing.`)
    return doc
  }
  const text = (id: string, section: string) => findSection(get(id), section)?.text ?? ''
  return {
    catalog,
    policies,
    ids: [...parsed.keys()],
    get,
    text,
    render(id, section, values) {
      try {
        return renderTemplate(text(id, section), values)
      } catch (error) {
        throw new Error(`Agent doc ${id}.md, ## ${section}: ${error instanceof Error ? error.message : String(error)}`)
      }
    },
    prompting: imagePrompting(find, [...parsed.keys()], catalog),
  }
}
