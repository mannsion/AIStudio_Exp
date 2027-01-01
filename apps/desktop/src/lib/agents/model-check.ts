import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '../events/resources'
import { APP_SCOPE } from '../query-scope'

/**
 * The boot check of the agents' saved models (src/server/agents/model-check.ts). It asks each provider the enabled
 * plugins' agents use for its model list once and reports what has to be fixed before the app opens: a saved model the
 * provider no longer lists (`stale`), and a provider whose listing does not say whether its models read pictures while
 * its "Takes pictures" setting is Automatic (`vision`). A provider that cannot be listed (`unreachable`) never blocks:
 * whether its saved names are valid is unknown.
 */
export type AgentModelScope = 'agent' | 'proxy'
export type StaleAgentModel = {
  scope: AgentModelScope
  /** the profile id in `app/settings` `agents` (scope agent) or `proxyAgents` (scope proxy) */
  id: string
  name: string
  provider: string
  providerLabel: string
  /** the saved model the provider no longer lists */
  model: string
  /** what the provider lists now, in its own order */
  models: string[]
}
export type ProviderVisionQuestion = { provider: string; providerLabel: string; /** the agents' models on it */ models: string[] }
export type UnreachableProvider = { provider: string; providerLabel: string; error: string }
export type AgentModelCheck = { stale: StaleAgentModel[]; vision: ProviderVisionQuestion[]; unreachable: UnreachableProvider[] }

const idText = v.pipe(v.string(), v.minLength(1), v.maxLength(200))
export const agentModelFixesSchema = v.strictObject({
  agents: v.pipe(v.array(v.strictObject({ scope: v.picklist(['agent', 'proxy']), id: idText, model: v.pipe(idText, v.trim(), v.minLength(1)) })), v.maxLength(100)),
  images: v.pipe(v.array(v.strictObject({ provider: idText, value: v.picklist(['yes', 'no']) })), v.maxLength(50)),
})
/** The user's answers: a new model per stale agent, and yes or no per provider asked about pictures. */
export type AgentModelFixes = v.InferOutput<typeof agentModelFixesSchema>

export const getAgentModelCheck = createServerFn({ method: 'GET' })
  .handler(async (): Promise<AgentModelCheck> => (await import('~/server/agents/model-check')).agentModelCheck())

/** Saves only the answered fields in `app/settings`, then checks again. */
export const fixAgentModels = createServerFn({ method: 'POST' })
  .validator((data: AgentModelFixes) => v.parse(agentModelFixesSchema, data))
  .handler(async ({ data }): Promise<AgentModelCheck> => (await import('~/server/agents/model-check')).applyAgentModelFixes(data))

export const agentModelCheckQuery = queryOptions({
  queryKey: ['agent-model-check'],
  meta: { ...APP_SCOPE, reads: [resources.settings('global', 'app/settings'), resources.settings('global', 'app/plugins'), resources.settings('global', 'app/catalog')] },
  queryFn: () => getAgentModelCheck(),
  retry: false,
})
