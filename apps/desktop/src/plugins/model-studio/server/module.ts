import type { AppPolicies } from '~/lib/policies/schema'
import { serverCapability, type PluginBackend, type PluginServerModule } from '~/server/plugins/backend'
import { parseForgeLoraAttachment, parseForgeRenderAttachment, studioServerCapability } from '../contracts/attachments'
import { loraForgeAgent } from './agent/profile'
import { loraForge } from './agent/tools'
import { forgeConversationStore } from './conversation-store'
import type { ForgeConversationStore, MergeBackend, ModelStudioBackend } from './context'
import { forgeJobs } from './forge-jobs'
import { registerForgePictures } from './pictures'
import { forgeStore } from './session-store'
import { mergeExpAgent } from './merge/agent/profile'
import { modelMerge } from './merge/agent/tools'
import { mergeJobs } from './merge/jobs'
import { mergeConversationStore, mergeStore } from './merge/store'
import { pictureForModel } from '~/server/agents/model-picture'

registerForgePictures()
// a merge candidate lives only in the merge engine's RAM until the user saves it: it is offered to no other page or agent

/** The forge agent: profile `lora-forge` (agent/profile.ts) and its toolset (agent/tools.ts), both with docs under `defaultSettings/agents/`. */
export { loraForgeAgent, loraForge as loraForgeToolset }

/** The merge agent: profile `merge-exp` (merge/agent/profile.ts) and its toolset `model-merge` (merge/agent/tools.ts). */
export { mergeExpAgent, modelMerge as modelMergeToolset }

export async function createModelStudioBackend(
  source: Omit<ModelStudioBackend, 'merge'> & { merge?: MergeBackend } = { store: forgeStore, jobs: forgeJobs, merge: { store: mergeStore, jobs: mergeJobs } }, policies?: AppPolicies,
  conversations: ForgeConversationStore = forgeConversationStore, mergeConversations: ForgeConversationStore = mergeConversationStore,
): Promise<PluginBackend> {
  const store = policies ? await source.store.capture(policies) : source.store
  const jobs = source.jobs
  const conversation = policies ? await conversations.capture(policies) : conversations
  const mergeSource = source.merge ?? { store: mergeStore, jobs: mergeJobs }
  const merge: MergeBackend = { store: policies ? await mergeSource.store.capture(policies) : mergeSource.store, jobs: mergeSource.jobs }
  const mergeConversation = policies ? await mergeConversations.capture(policies) : mergeConversations

  /** A render's words; null when the session or render is gone. */
  async function describeRender(sessionId: string, renderId: string): Promise<string | null> {
    const [session, render] = await Promise.all([store.session(sessionId).catch(() => null), store.render(sessionId, renderId).catch(() => null)])
    if (!session || !render) return null
    const rack = render.recipe.rack.filter((lora) => !lora.muted).map((lora) => `${lora.name} ${lora.strength}`).join(', ') || 'no LoRAs'
    const features = render.features.map((feature) => `${feature.name}${feature.score === null ? '' : ` ${feature.score}`}`).join(', ')
    return `render ${renderId} of session ${sessionId} ("${session.name}"): "${render.label}", seed ${render.recipe.seed}, rack: ${rack}`
      + `${render.scores.concept === null ? '' : `, concept score ${render.scores.concept}`}${features ? `, features: ${features}` : ''}${render.trace ? ', traced' : ''}`
  }
  const readRenderImage = (sessionId: string, renderId: string) => store.readImage(sessionId, renderId).catch(() => null)

  return {
    id: 'model-studio', context: { store, jobs, merge } satisfies ModelStudioBackend,
    subjects: [{
      kind: 'forge-session', label: 'Forge session', store: conversation, href: (id) => `/studio/lora/${encodeURIComponent(id)}`,
      job: async () => null, cancelWork: (id) => jobs.cancel(id), listWork: () => jobs.list(),
    }, {
      kind: 'merge-experiment', label: 'Merge experiment', store: mergeConversation, href: (id) => `/studio/merge/${encodeURIComponent(id)}`,
      job: async () => null, cancelWork: (id) => merge.jobs.cancel(id), listWork: () => merge.jobs.list(),
    }],
    capabilities: [serverCapability(studioServerCapability, { describeRender, readRenderImage })],
    attachments: {
      'forge-render': {
        capability: studioServerCapability,
        async describe(value) {
          const item = parseForgeRenderAttachment(value)
          return await describeRender(item.sessionId, item.renderId) ?? `render ${item.renderId} of session ${item.sessionId}: no longer there`
        },
        async image(value, policies) {
          const item = parseForgeRenderAttachment(value)
          if (!await describeRender(item.sessionId, item.renderId)) return null
          const bytes = await readRenderImage(item.sessionId, item.renderId)
          return bytes ? pictureForModel(bytes, policies.agents.modelPictures) : null
        },
      },
      'forge-lora': {
        capability: studioServerCapability,
        async describe(value) {
          const item = parseForgeLoraAttachment(value)
          const fingerprint = item.sha256 ? await store.fingerprint(item.sha256).catch(() => null) : null
          const known = fingerprint?.traits.length ? `; found to do: ${fingerprint.traits.map((trait) => `${trait.feature} (${trait.components} components)`).join(', ')}` : ''
          return `LoRA "${item.name || item.lora}" (loader name ${item.lora})${known}`
        },
      },
    },
  }
}

export const modelStudioServerModule: PluginServerModule = {
  id: 'model-studio', profiles: { 'lora-forge': loraForgeAgent, 'merge-exp': mergeExpAgent }, toolsets: [loraForge, modelMerge], createBackend: (policies) => createModelStudioBackend(undefined, policies),
}
