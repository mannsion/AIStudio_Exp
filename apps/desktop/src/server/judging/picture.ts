import { createAgentTurnClient, type AgentTurnClient } from '../agents/conductor'
import { getProviderApiKey, type ProviderApiKey } from '../api-keys'
import { agentDocStore, globalAgentDocStore } from '../agent-docs/store'
import { aiProxy } from '../ai-proxy/client'
import { pictureForModel } from '../agents/model-picture'
import { isCompletePng, pngSize } from '../image-runs/png'
import { readPolicies } from '../policies/store'
import { readSettings } from '../settings-store'
import { effectiveProvider, effectiveProviderSettings } from '../../lib/providers'
import { readCatalog } from '../catalog/store'
import type { AgentDocs } from '../../lib/agent-docs/docs'
import type { AppSettings } from '../../lib/app-settings'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { AppPolicies } from '../../lib/policies/schema'
import type { JudgeRecord } from '../../lib/pictures/types'
import { parseJudgeAnswer } from './answer'

/**
 * The picture judge: a model that sees pictures (app/settings `judge`, chosen in Settings › Plugins › Image › Picture
 * judge) describes one picture for later use by image agents: caption, tags, subjects, style, quality with problems, written
 * text and NSFW. It asks Conductor's one-off question (POST /agents/ask, no turn) with the agent doc `judges/picture`,
 * and answers a `JudgeRecord` always: `unavailable` when no judge can run, `failed` when it ran badly, else `ready`.
 */
const DOC = 'judges/picture'

export type JudgeDeps = {
  settings: () => Promise<AppSettings>
  catalog: () => Promise<AppCatalog>
  policies: () => Promise<AppPolicies>
  /** The agent docs in effect: the active workspace's copies when a workspace is open, else the global ones. */
  docs: () => Promise<AgentDocs>
  credential: (provider: string) => Promise<ProviderApiKey>
  /** Makes sure Conductor has the current providers before the question goes. */
  ready: () => Promise<void>
  ask: AgentTurnClient['askModel']
  now: () => number
}

const appDeps: JudgeDeps = {
  settings: readSettings, catalog: readCatalog, policies: readPolicies,
  docs: async () => { try { return await agentDocStore.load() } catch { return await globalAgentDocStore.load() } },
  credential: getProviderApiKey, ready: () => aiProxy.ensureConfigured(), ask: (input, signal) => createAgentTurnClient().askModel(input, signal), now: () => Date.now(),
}

/** Judges one PNG. Throws only when `options.signal` stops it; every other outcome is a record. */
export async function judgePicture(png: Uint8Array, options: { workspaceId: string; signal?: AbortSignal; purpose?: string }, deps: JudgeDeps = appDeps): Promise<JudgeRecord> {
  const unavailable = (reason: string): JudgeRecord => ({ state: 'unavailable', at: deps.now(), reason })
  const failed = (error: string): JudgeRecord => ({ state: 'failed', at: deps.now(), error })
  const settings = await deps.settings()
  const judge = settings.judge
  if (!judge) return unavailable('No picture judge is set. Choose a model that sees pictures in Settings › Plugins › Image › Picture judge.')
  const label = effectiveProvider(judge.provider, await deps.catalog(), settings)?.label ?? judge.provider
  if (!effectiveProviderSettings(judge.provider, settings)?.enabled) return unavailable(`The picture judge's provider (${label}) is turned off. Turn it on in Settings › AI Providers.`)
  const key = await deps.credential(judge.provider)
  if (!key.ok) return unavailable(`The picture judge's provider (${label}) has no key: ${key.error}`)
  const policies = await deps.policies()
  const timeoutMs = policies.import.judgeTimeoutMs
  const size = isCompletePng(png) ? pngSize(png) : null
  let system: string, prompt: string
  try {
    const docs = await deps.docs()
    system = docs.render(DOC, 'Instructions', {})
    prompt = docs.render(DOC, 'Request', { size: size ? `${size.width}×${size.height}` : '' })
  } catch (error) {
    return failed(error instanceof Error ? error.message : String(error))
  }
  // a timer of its own (AbortSignal.timeout does not keep the process waiting for it)
  const timeout = new AbortController()
  const timer = setTimeout(() => timeout.abort(new DOMException('The picture judge did not answer in time.', 'TimeoutError')), timeoutMs)
  const signal = options.signal ? AbortSignal.any([options.signal, timeout.signal]) : timeout.signal
  try {
    await deps.ready()
    const answer = await abortable(signal, deps.ask({
      workspaceId: options.workspaceId, provider: judge.provider, model: judge.model, system, prompt, images: [pictureForModel(png, policies.agents.modelPictures)],
      reasoning: policies.judge.reasoning, thinkingTokens: policies.judge.thinkingTokens, label: 'Picture judge',
      source: { kind: 'judge', label: `Picture judge · ${options.purpose ?? 'Pictures'}` },
    }, signal))
    return parseJudgeAnswer(answer, `${judge.provider} / ${judge.model}`, deps.now())
  } catch (error) {
    if (options.signal?.aborted) throw error
    if (timeout.signal.aborted) return failed(`The picture judge did not answer within ${Math.round(timeoutMs / 1000)} seconds.`)
    return failed(error instanceof Error ? error.message : String(error))
  } finally {
    clearTimeout(timer)
  }
}

/** `work`, ended by `signal` (already aborted included) even when the work itself never looks at it. */
function abortable<T>(signal: AbortSignal, work: Promise<T>): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason)
  return new Promise<T>((resolve, reject) => {
    const stop = () => reject(signal.reason)
    signal.addEventListener('abort', stop, { once: true })
    work.then(
      (value) => { signal.removeEventListener('abort', stop); resolve(value) },
      (error) => { signal.removeEventListener('abort', stop); reject(error) },
    )
  })
}
