import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { ImageJob } from '../image-runs/types'
import { getProfile } from './catalog'
import type { AgentAttachment, AgentContextInfo, AgentMemory, AgentMessage, AgentModelStatus, AgentTurn } from './types'
import { createAgentValidation, agentIdSchema } from './validation'
import { applyAgentLive } from './live'
import { resources } from '../events/resources'
import { pluginForAgent } from '~/plugins/registry/manifests'

/**
 * Server functions every agent panel uses, for any profile and subject
 * (src/server/agents/sessions.ts, a thin client of Conductor's agent turns).
 * The panel reads one view: the subject's conversation from the workspace
 * workspace plus the session's live turn, waiting requests and image run.
 */
export type AgentConversationView = {
  sessionId: string
  /** The subject's name. */
  label: string
  messages: AgentMessage[]
  memory: AgentMemory
  turn: AgentTurn | null
  /** Requests waiting behind the running turn, oldest first. */
  queued: { messageId: string; text: string; createdAt: number }[]
  job: ImageJob | null
}

async function schemas() {
  const { readRuntimeConfiguration } = await import('~/server/policies/configuration')
  const { catalog, policies } = await readRuntimeConfiguration()
  const profileId = v.picklist(catalog.agentProfiles.map((profile) => profile.id))
  return { ...createAgentValidation(policies), profileId, target: v.strictObject({ profileId, subjectId: agentIdSchema }), sessionId: v.pipe(v.string(), v.minLength(3), v.maxLength(policies.validation.identifierChars)) }
}


export const getAgentConversation = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => v.parse((await schemas()).target, value))
  .handler(async ({ data }): Promise<AgentConversationView | null> => {
    const { agentSessions } = await import('~/server/agents/sessions')
    const { appServices } = await import('~/server/agents/services')
    const { subjectAdapters } = await import('~/server/agents/subjects')
    const state = await agentSessions.get(data.profileId, data.subjectId)
    const services = await appServices()
    const doc = await subjectAdapters(services)[getProfile(data.profileId, await services.catalog())!.subject].store.get(data.subjectId)
    if (!doc) return null
    return { sessionId: state.sessionId, label: doc.name, messages: doc.messages, memory: doc.memory, turn: state.turn, queued: state.queued, job: state.job }
  })

export const sendAgentMessage = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; message: string; attachments?: AgentAttachment[] }) =>
    { const current = await schemas(); return v.parse(v.strictObject({ ...current.target.entries, message: current.agentRequestText, attachments: v.optional(current.agentAttachmentsSchema) }), value) })
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.send(data)
    return { ok: true as const }
  })

/** Send a request that did not run again (its failed copy is removed). */
export const retryAgentMessage = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; messageId: string }) => v.parse(v.strictObject({ ...(await schemas()).target.entries, messageId: agentIdSchema }), value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.retry(data.profileId, data.subjectId, data.messageId)
    return { ok: true as const }
  })

export const deleteAgentMessage = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string; messageId: string }) => v.parse(v.strictObject({ ...(await schemas()).target.entries, messageId: agentIdSchema }), value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.deleteMessage(data.profileId, data.subjectId, data.messageId)
    return { ok: true as const }
  })

/** A new chat: clears the subject's conversation and summary; refused while its agent works. */
export const resetAgentConversation = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => v.parse((await schemas()).target, value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.reset(data.profileId, data.subjectId)
    return { ok: true as const }
  })

/** Stop the running turn and every waiting request of a session. */
export const stopAgentSession = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string }) => v.parse(v.strictObject({ sessionId: (await schemas()).sessionId }), value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.cancel(data.sessionId)
    return { ok: true as const }
  })

/** Steer a running turn: the agent reads the message before its next model request and keeps going. */
export const steerAgentTurn = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; turnId: string; text: string }) => {
    const current = await schemas()
    const { readRuntimeConfiguration } = await import('~/server/policies/configuration')
    const { policies } = await readRuntimeConfiguration()
    return v.parse(v.strictObject({ sessionId: current.sessionId, turnId: agentIdSchema, text: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(policies.agents.traceChars)) }), value)
  })
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.steer(data.sessionId, data.turnId, data.text)
    return { ok: true as const }
  })

export const cancelQueuedAgentMessage = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; messageId: string; steered?: boolean }) => v.parse(v.strictObject({ sessionId: (await schemas()).sessionId, messageId: agentIdSchema, steered: v.optional(v.boolean()) }), value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.cancelQueued(data.sessionId, data.messageId, data.steered ?? false)
    return { ok: true as const }
  })

export const getAgentContext = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => v.parse((await schemas()).target, value))
  .handler(async ({ data }): Promise<AgentContextInfo> => {
    const { agentSessions } = await import('~/server/agents/sessions')
    return agentSessions.contextInfo(data.profileId, data.subjectId)
  })

export const compactAgentConversation = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => v.parse((await schemas()).target, value))
  .handler(async ({ data }): Promise<AgentContextInfo> => {
    const { agentSessions } = await import('~/server/agents/sessions')
    return agentSessions.compact(data.profileId, data.subjectId)
  })

/** Which model the profile's agent will use (in one session: its own choice when it has one), or why it cannot run yet. */
export const getAgentModel = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId?: string }) => {
    const { profileId, target } = await schemas()
    return v.parse(v.strictObject({ profileId, subjectId: v.optional(target.entries.subjectId) }), value)
  })
  .handler(async ({ data }): Promise<AgentModelStatus> => {
    const { agentModelStatus } = await import('~/server/agents/model')
    const { readSettings } = await import('~/server/settings-store')
    let own: import('./overrides').AgentSessionOverrides['model']
    if (data.subjectId) {
      const { agentToolProvider } = await import('~/server/agents/sessions')
      const { services, profile } = await agentToolProvider.resolve(data.profileId)
      own = (await profile.sessionOverrides?.(services, data.subjectId))?.model
    }
    const choice = own ?? (await readSettings()).agents[data.profileId] ?? { provider: '', model: '' }
    const { readCatalog } = await import('~/server/catalog/store')
    const status = await agentModelStatus(choice, getProfile(data.profileId, await readCatalog())!.name.toLowerCase())
    return status.ok && own ? { ...status, session: true } : status
  })

/** What a provider's model can be told: its think levels (with the provider's names), speeds, context window and output limit. */
export const getModelTuning = createServerFn({ method: 'POST' })
  .validator((value: { provider: string; model: string }) => v.parse(v.strictObject({ provider: v.pipe(v.string(), v.maxLength(200)), model: v.pipe(v.string(), v.maxLength(400)) }), value))
  .handler(async ({ data }): Promise<import('./tuning').ModelTuningInfo> => {
    const { modelTuning } = await import('~/server/agents/tuning')
    const { readSettings } = await import('~/server/settings-store')
    const { readCatalog } = await import('~/server/catalog/store')
    const { readPolicies } = await import('~/server/policies/store')
    const { providerModelsWithMeta } = await import('~/server/providers/models')
    const { aiProxy } = await import('~/server/ai-proxy/client')
    const { thinkingLevelMap: _map, ...info } = await modelTuning(data.provider, data.model, {
      settings: readSettings,
      catalog: readCatalog,
      policies: readPolicies,
      models: (provider) => providerModelsWithMeta(provider, { settings: readSettings, catalog: readCatalog, proxy: aiProxy }),
    })
    return info
  })

export function modelTuningQuery(provider: string, model: string) {
  return queryOptions({
    queryKey: ['model-tuning', provider, model],
    queryFn: () => getModelTuning({ data: { provider, model } }),
    enabled: Boolean(provider && model),
    staleTime: Infinity,
    meta: { reads: [resources.settings('global', 'app/settings'), resources.settings('global', 'app/catalog'), resources.settings('global', 'app/policies')] },
  })
}

/** The workspace document holding a subject's conversation, as its owning plugin declares it. */
function conversationDocument(profileId: string, subjectId: string): string | null {
  const agent = pluginForAgent(profileId)?.agents.find((entry) => entry.id === profileId)
  return agent ? agent.document.replace('{subject}', subjectId) : null
}

/** The session's conversation (messages, memory); refreshed when its document changes. {@link agentLiveStateQuery} carries the turn/queue/job while a turn runs. */
export function agentConversationQuery(profileId: string, subjectId: string) {
  const document = conversationDocument(profileId, subjectId)
  return queryOptions({
    queryKey: ['agent-conversation', profileId, subjectId],
    queryFn: () => getAgentConversation({ data: { profileId, subjectId } }),
    enabled: Boolean(subjectId),
    meta: { reads: document ? [resources.files('workspace', document)] : [] },
  })
}

/** Just the running turn, queue and image job of a session, from Conductor's live session view with no file
 * document read, kept current from `agent.turn` and `image.run` events (src/lib/agents/live.ts). It returns
 * null once nothing is busy, which is the cue to refetch the full conversation once. */
export type AgentLiveState = { turn: AgentTurn | null; queued: { messageId: string; text: string; createdAt: number }[]; job: ImageJob | null } | null

export const getAgentLiveState = createServerFn({ method: 'POST' })
  .validator(async (value: { profileId: string; subjectId: string }) => v.parse((await schemas()).target, value))
  .handler(async ({ data }): Promise<AgentLiveState> => {
    const { agentSessions } = await import('~/server/agents/sessions')
    const sessionId = agentSessions.sessionId(data.profileId, data.subjectId)
    const busy = await agentSessions.list()
    const found = busy.find((entry) => entry.sessionId === sessionId)
    return found ? { turn: found.turn, queued: found.queued, job: found.job } : null
  })

export function agentLiveStateQuery(profileId: string, subjectId: string) {
  return queryOptions({
    queryKey: ['agent-live', profileId, subjectId],
    queryFn: () => getAgentLiveState({ data: { profileId, subjectId } }),
    enabled: Boolean(subjectId),
    meta: { reads: [resources.agent(`${profileId}:${subjectId}`), resources.run(subjectId)], apply: applyAgentLive },
  })
}

export function agentModelQuery(profileId: string, policies: import('../policies/schema').AppPolicies, subjectId?: string) {
  return queryOptions({
    queryKey: ['agent-model', profileId, subjectId ?? null],
    queryFn: () => getAgentModel({ data: subjectId ? { profileId, subjectId } : { profileId } }),
    staleTime: policies.polling.agentIdleMs,
    // The model choice, the catalog and the services it runs on.
    meta: { reads: [resources.settings('global', 'app/settings'), resources.settings('global', 'app/catalog'), resources.services] },
  })
}
