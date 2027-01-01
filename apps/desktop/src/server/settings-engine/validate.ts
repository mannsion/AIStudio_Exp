import * as v from 'valibot'
import { parseAppSettings } from '../../lib/app-settings'
import { agentDocSpec, requiredAgentDocIds, validateAgentDoc } from '../../lib/agent-docs/catalog'
import { createAgentDocs } from '../../lib/agent-docs/docs'
import { parseImageInferenceConfig } from '../../lib/image-inference/config'
import { createImageLearningSchema, IMAGE_LEARNING_DOCUMENT } from '../../lib/image-inference/learning'
import { createWorkspaceSettingsSchema } from '../../lib/settings-engine/schemas'
import { createUiPreferencesSchema } from '../../lib/ui-state'
import type { SettingsDocument } from '../../lib/settings-engine/types'
import { validatePluginSettingsDocument } from '~/plugins/registry/settings'
import { catalogFromDocuments, parseCatalog, type AppCatalog } from '../../lib/catalog/schema'
import { policiesFromDocuments, parsePolicies, type AppPolicies } from '../../lib/policies/schema'
import { parseStartupSettings } from '../../lib/startup/config'
import { parseConductorPolicy } from '../../../../../infrastructure/conductor/contracts/policy'
import { parseServiceSettings } from '../../lib/services/config'
import { parsePluginSettings } from '../../lib/plugins/config'

export function validateSetting(document: SettingsDocument, documents: readonly SettingsDocument[]): void {
  const catalog = catalogFromDocuments(documents)
  const policies = policiesFromDocuments(documents)
  if (document.id === 'app/catalog') { parseCatalog(document.value); return }
  if (document.id === 'app/policies') { parsePolicies(document.value); return }
  if (document.id === 'app/startup') { parseStartupSettings(document.value); return }
  if (document.id === 'app/conductor') { parseConductorPolicy(document.value); return }
  if (document.id === 'app/services') { parseServiceSettings(document.value); return }
  if (document.id === 'app/plugins') { parsePluginSettings(document.value); return }
  if (document.kind === 'markdown') {
    const id = document.id.replace(/^agents\//, '')
    if (!document.id.startsWith('agents/') || !agentDocSpec(id, catalog)) throw new Error('Unknown agent settings document.')
    const problems = validateAgentDoc(id, String(document.value), catalog)
    if (problems.length) throw new Error(problems.join('\n'))
    return
  }
  if (document.id === 'app/settings') { parseAppSettings(document.value, catalog, policies); return }
  if (validatePluginSettingsDocument(document.id, document.value, catalog, policies)) return
  if (document.id === 'app/ui') { v.parse(createUiPreferencesSchema(policies), document.value); return }
  if (document.id === IMAGE_LEARNING_DOCUMENT) { v.parse(createImageLearningSchema(policies), document.value); return }
  if (document.id === 'workspace/settings') {
    const value = v.parse(createWorkspaceSettingsSchema(catalog, policies), document.value)
    for (const entry of Object.values(value.agents)) parseImageInferenceConfig(entry.imageInference, catalog, policies)
    return
  }
  throw new Error(`No settings module is registered for ${document.id}.`)
}

export function validateSettingsSet(documents: readonly SettingsDocument[]): void {
  const catalog = catalogFromDocuments(documents)
  const ids = new Set(documents.map((document) => document.id))
  for (const id of ['app/settings', 'app/ui', 'app/catalog', 'app/policies', 'app/startup', 'app/conductor', 'app/services', 'app/plugins', 'workspace/settings', 'workspace/creation', ...requiredAgentDocIds(catalog).map((id) => `agents/${id}`)]) {
    if (!ids.has(id)) throw new Error(`Required settings document is missing: ${id}. Restore the shipped defaults.`)
  }
  const texts = Object.fromEntries(documents.filter((document) => document.kind === 'markdown').map((document) => [document.id.slice('agents/'.length), String(document.value)]))
  if (Object.keys(texts).length) createAgentDocs(texts, catalog, policiesFromDocuments(documents))
}
