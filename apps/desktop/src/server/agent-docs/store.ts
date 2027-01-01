import { agentDocSpec } from '../../lib/agent-docs/catalog'
import { createAgentDocs, type AgentDocs } from '../../lib/agent-docs/docs'
import { parseAgentDoc, replaceAgentSection } from '../../lib/agent-docs/format'
import type { AgentDocDetail, AgentDocSummary } from '../../lib/agent-docs/types'
import { decodeSettingsDocument } from '../../lib/settings-engine/documents'
import type { SettingsDetail, SettingsScope } from '../../lib/settings-engine/types'
import { catalogFromDocuments, type AppCatalog } from '../../lib/catalog/schema'
import { policiesFromDocuments } from '../../lib/policies/schema'
import { settingsEngine, type SettingsEngine } from '../settings-engine/service'
import { activeWorkspace } from '../workspaces/session'

/** Runtime agent instructions always come from the settings engine, never directly from disk. */
export function createAgentDocStore(engine: Pick<SettingsEngine, 'list' | 'read' | 'update' | 'reset' | 'snapshot'>, scope: SettingsScope = 'workspace') {
  const catalog = async () => catalogFromDocuments(await engine.snapshot('global'))
  function detailFrom(document: SettingsDetail, workspace: string | null, definitions: AppCatalog): AgentDocDetail {
    const id = document.id.slice('agents/'.length)
    const spec = agentDocSpec(id, definitions)
    if (!spec) throw new Error('Unknown agent document.')
    const current = String(document.value)
    const parent = document.defaultSource ? decodeSettingsDocument(document.path, document.defaultSource) : null
    const parsed = parseAgentDoc(current)
    return {
      id, title: parsed.title || id, description: parsed.intro, group: spec.group, sections: spec.sections,
      defaultText: parent ? String(parent.value) : '', overrideText: document.inherited ? null : current,
      workspace,
      file: `defaultSettings/${document.path}`,
    }
  }
  const workspaceName = () => scope === 'workspace' ? activeWorkspace()?.name ?? 'Workspace' : 'Global settings'
  async function detail(id: string): Promise<AgentDocDetail> {
    const workspace = workspaceName()
    return detailFrom(await engine.read(scope, `agents/${id}`), workspace, await catalog())
  }
  return {
    async load(): Promise<AgentDocs> {
      const snapshot = await engine.snapshot(scope)
      const documents = snapshot.filter((document) => document.id.startsWith('agents/'))
      return createAgentDocs(Object.fromEntries(documents.map((document) => [document.id.slice(7), String(document.value)])), catalogFromDocuments(snapshot), policiesFromDocuments(snapshot))
    },
    async list(): Promise<AgentDocSummary[]> {
      const definitions = await catalog()
      return (await engine.list(scope)).filter((document) => document.id.startsWith('agents/')).map((document) => {
        const id = document.id.slice(7)
        const parsed = parseAgentDoc(String(document.value))
        return { id, title: parsed.title || id, description: parsed.intro.split('\n')[0] ?? '', group: agentDocSpec(id, definitions)!.group, overridden: !document.inherited, text: String(document.value) }
      })
    },
    detail,
    async save(id: string, text: string): Promise<AgentDocDetail> {
      const workspace = workspaceName()
      return detailFrom(await engine.update(scope, `agents/${id}`, () => text), workspace, await catalog())
    },
    /**
     * Promotes one section into this scope's copy of the doc: the copy in effect (or the default) with that section's
     * body replaced and its editing notes kept. Used by a session's section change when the user promotes it.
     */
    async setSection(id: string, section: string, body: string): Promise<AgentDocDetail> {
      const current = await detail(id)
      const text = replaceAgentSection(current.overrideText ?? current.defaultText, section, body)
      return detailFrom(await engine.update(scope, `agents/${id}`, () => text), workspaceName(), await catalog())
    },
    async revert(id: string): Promise<AgentDocDetail | null> {
      const workspace = workspaceName()
      const document = await engine.reset(scope, `agents/${id}`)
      return document ? detailFrom(document, workspace, await catalog()) : null
    },
  }
}

export type AgentDocStore = ReturnType<typeof createAgentDocStore>
export const agentDocStore = createAgentDocStore(settingsEngine)
export const globalAgentDocStore = createAgentDocStore(settingsEngine, 'global')
