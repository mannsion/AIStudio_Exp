import { readdirSync, readFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { agentDocSpec } from '../../lib/agent-docs/catalog'
import { type AgentDocs, createAgentDocs } from '../../lib/agent-docs/docs'
import { defaultSettingsDirectory } from '../settings-engine/defaults'
import { parseCatalog } from '../../lib/catalog/schema'
import { parsePolicies } from '../../lib/policies/schema'

/** Shipped seed docs; used by isolated fixtures, never as runtime agent settings. */
export function defaultAgentDocsDirectory(): string {
  return join(defaultSettingsDirectory(), 'agents')
}

/**
 * Shipped Markdown fixtures read synchronously for isolated tests. Runtime
 * consumers use agentDocStore, backed by the global/workspace settings engine.
 */
export function defaultAgentDocs(directory = defaultAgentDocsDirectory()): AgentDocs {
  const catalog = parseCatalog(JSON.parse(readFileSync(join(directory, '..', 'app', 'catalog.json'), 'utf8')).value)
  const policies = parsePolicies(JSON.parse(readFileSync(join(directory, '..', 'app', 'policies.json'), 'utf8')).value)
  const texts: Record<string, string> = {}
  const walk = (dir: string) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walk(full)
      else if (entry.name.endsWith('.md')) {
        const id = relative(directory, full).replaceAll('\\', '/').replace(/\.md$/, '')
        if (agentDocSpec(id, catalog)) texts[id] = readFileSync(full, 'utf8')
      }
    }
  }
  walk(directory)
  return createAgentDocs(texts, catalog, policies)
}
