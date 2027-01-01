import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { ActiveImageInference } from '~/lib/image-inference/config'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import type { AgentServices } from '~/server/agents/services'
import { excerpt } from '~/server/agents/tools'
import { modelStudioBackend, type ForgeStore } from '../context'
import { forgeInferenceConfig } from '../../domain/forge-setup'
import type { ForgeDraft, ForgeSetup, RackLora, Signature } from '../../contracts/types'
import { describeTask } from './tasks'
import { rackWords, statusWords } from './work'

/**
 * The forge agent: sees one session, its concept, setup and rack, the best renders, the selected render, its signatures,
 * drafts, task and status card, and works them (agent doc profiles/lora-forge). The session owns its image setup, on
 * the one engine LoRA Forge runs (Qwen-Image 2.1): its model, steps, size and sampler; the rack is not part of it, since
 * LoRAs run as side branches of each render (AIStudioForgeRuntime) and not through the engine's LoRA chain.
 */
export const FORGE_ENGINE = 'qwen-image'

/** The engine a session's work runs on right now: its setup under the workspace's picture levels (domain/forge-setup.ts), resolved like the edit boards' through the app's resolver, loaded on use. */
export async function forgeInference(store: Pick<ForgeStore, 'session'>, sessionId: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>, services: Pick<AgentServices, 'resolveImageInference'>): Promise<ActiveImageInference> {
  const session = await store.session(sessionId)
  if (!session) throw new Error('This session no longer exists.')
  const config = forgeInferenceConfig(session.setup, await (await import('~/server/picture-setup/workspace')).workspacePictureLevels(FORGE_ENGINE))
  if (services.resolveImageInference) return await services.resolveImageInference(config, docs)
  return (await import('~/server/image-inference/active')).resolveActiveImageInference(config, docs)
}

const oneLine = (value: string) => value.replace(/\s+/g, ' ').trim()
const rackLine = (rack: readonly RackLora[]) => rack.map((lora) => `- ${lora.name} (${lora.lora}) · strength ${lora.strength}${lora.muted ? ' · muted' : ''}${lora.blocks ? ' · per-block strengths' : ''}${lora.components ? ' · some components off' : ''}`).join('\n')

const signatureLine = (signature: Signature) =>
  `- ${signature.id} "${signature.name}" · feature ${signature.feature} · ${signature.components.length} components${signature.causal ? ` · causal ${Math.round(signature.causal.delta * 100) / 100} ± ${Math.round(signature.causal.spread * 100) / 100} on ${signature.causal.prompts} prompts` : ' · not proven by a hunt'}`

const draftLine = (draft: ForgeDraft) =>
  `- ${draft.id} · ${draft.parts.length} signatures${draft.extra.length ? ` + ${draft.extra.length} components` : ''} · ${draft.rank === null ? 'exact rank' : `rank ${draft.rank}`} · ${draft.saved ? 'saved by the user' : draft.form.name ? `Save form filled ("${draft.form.name}")` : 'Save form empty'}`

export const loraForgeAgent: AgentProfileAdapter = {
  // the session's own changes (`/sysprompt`, `/tools`, rewritten sections), kept in its conversation document
  sessionOverrides: (services, subjectId) => readSubjectOverrides(services, 'forge-session', subjectId),
  saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, 'forge-session', subjectId, next),
  // the session's own setup, resolved on the Qwen-Image 2.1 engine
  imageInference: (services, subjectId, docs) => forgeInference(modelStudioBackend(services).store, subjectId, docs, services),
  values: async (subject, services) => {
    const { store, jobs } = modelStudioBackend(services)
    const session = await store.session(subject.id)
    if (!session) throw new Error('This session no longer exists.')
    // leftovers of a restart run again as soon as the agent starts a turn
    await jobs.resume(session.id)
    const renders = await store.renders(session.id)
    const setup = [
      session.setup.model ? `model ${session.setup.model.split('/').pop()}` : "the engine's default model", session.setup.steps ? `${session.setup.steps} steps` : '', session.setup.size ?? '', session.setup.sampler ?? '',
    ].filter(Boolean).join(', ')

    const board = renders.filter((render) => render.status === 'complete' && render.concept !== null).sort((a, b) => b.concept! - a.concept!).slice(0, 5)
      .map((render) => `- ${render.id} · ${render.concept}/10 · ${render.loras.map((lora) => `${lora.name} ${lora.strength}`).join(', ') || 'no LoRAs'}`).join('\n')

    const render = session.selected ? await store.render(session.id, session.selected).catch(() => null) : null
    const selected = render
      ? `${render.id} "${excerpt(render.label, 80)}" · seed ${render.recipe.seed} · rack: ${rackWords(render.recipe.rack) || 'none'} · ${render.scores.concept === null ? 'not rated' : `concept ${render.scores.concept}/10`}`
        + `${render.features.length ? ` · features: ${render.features.map((feature) => `${feature.name}${feature.score === null ? '' : ` ${feature.score}/10`}${feature.mask === null && feature.phrase ? ' (no mask)' : ''}`).join(', ')}` : ' · no features yet'} · ${render.trace ? 'traced' : 'not traced'}`
      : null

    const context = { services, signal: new AbortController().signal }
    return {
      session_name: session.name, concept: oneLine(session.concept.prompt) || null, negative: oneLine(session.concept.negative) || null, setup, mode: session.mode,
      rack: rackLine(session.rack) || null,
      renders: `${renders.length} (${renders.filter((item) => item.status === 'complete').length} finished, ${renders.filter((item) => item.status === 'running' || item.status === 'queued').length} waiting)`,
      leaderboard: board || null, selected,
      signatures: session.signatures.map(signatureLine).join('\n') || null,
      drafts: session.drafts.map(draftLine).join('\n') || null,
      // a running task is described; otherwise the one the previous request ended with, so a search can carry on from it
      task: session.task ? await describeTask(context, session, session.task) : session.lastTask ? `Ended with the previous request: ${await describeTask(context, session, session.lastTask, true)}` : null,
      status: statusWords(session.status),
    }
  },
}

