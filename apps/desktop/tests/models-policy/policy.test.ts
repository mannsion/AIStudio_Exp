import { test } from 'bun:test'
import type { HubEvent } from '../../src/lib/events/contract.ts'
import { resolveImageInference, inferenceProblem } from '../../src/lib/image-inference/config.ts'
import { hiddenChoices } from '../../src/lib/image-inference/catalog.ts'
import { HIDDEN_BY_NSFW_REASON } from '../../src/lib/models-policy/policy.ts'
import { imageModelCatalog } from '../../src/server/image-inference/catalog.ts'
import { createImageRuns, runModels, type ImageRunDeps, type ImageRunRequest } from '../../src/server/image-runs/runner.ts'
import { checkFor, createModelPolicyEnforcer } from '../../src/server/models-policy/enforce.ts'
import { modelPolicyFor } from '../../src/server/models-policy/policy.ts'
import type { WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import type { ModelPage, Taxonomy, WeightroomClient } from '../../src/server/weightroom/client.ts'
import { TEST_CATALOG } from '../support/settings.ts'
import { prompting } from '../support/agent-docs.ts'

/** The image-model NSFW policy: hidden from pickers, invalid when saved, refused at admission, cancelled on toggle-off. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function waitFor(check: () => boolean, timeoutMs = 2000) {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    if (check()) return
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
  throw new Error('waitFor timed out')
}

type Summary = ModelPage['items'][number]
const summary = (name: string, kind: string, folder: string, file: string, nsfw: boolean): Summary => ({
  id: crypto.randomUUID(), name, kind, family: 'illustrious', version: 'v1', tags: [], nsfw, triggerWords: [], createdAt: '', updatedAt: '',
  format: 'safetensors', precision: null, size: 1, source: 'civitai', sourceRef: 'civitai:1@1', confidence: 1,
  links: [{ view: 'comfyui', folder, name: file }],
} as unknown as Summary)

const taxonomy = { kinds: [], targets: [], families: [{ id: 'sdxl', label: 'SDXL', modality: 'image', aliases: {} }, { id: 'illustrious', label: 'Illustrious XL', parent: 'sdxl', modality: 'image', aliases: {} }] } as unknown as Taxonomy

function weightroom(pages: Record<string, Summary[]>): () => WeightroomClient {
  return () => ({
    health: async () => { throw new Error('no health') },
    ensure: async () => { throw new Error('unused') },
    jobs: async () => [],
    models: async (query = {}) => {
      const items = pages[String(query.kind)] ?? []
      return { items, total: items.length, facets: { kinds: {}, families: {}, sources: {} } }
    },
    taxonomy: async () => taxonomy,
  }) as unknown as WeightroomClient
}

const pages = {
  checkpoint: [summary('Safe XL', 'checkpoint', 'checkpoints', 'sdxl/safe.safetensors', false), summary('Spicy XL', 'checkpoint', 'checkpoints', 'sdxl/spicy.safetensors', true)],
  lora: [summary('Ink', 'lora', 'loras', 'sdxl/ink.safetensors', false), summary('Lewd', 'lora', 'loras', 'sdxl/lewd.safetensors', true)],
  vae: [summary('Anime VAE', 'vae', 'vae', 'sdxl/anime.safetensors', false), summary('Odd VAE', 'vae', 'vae', 'sdxl/odd.safetensors', true)],
}

const catalogFor = (nsfw: boolean) => imageModelCatalog('sdxl', {
  catalog: async () => TEST_CATALOG, weightroom: weightroom(pages),
  loadWorkflow: async (name) => ({ name, parameters: { model: { type: 'string', required: true } }, outputs: {}, graph: {} }) as WorkflowDefinition,
  policy: async () => modelPolicyFor({ nsfw }),
})

test('with NSFW off the catalog lists only unflagged models, LoRAs and VAEs; on, everything', async () => {
  const off = await catalogFor(false)
  assert(off.models.map((model) => model.name).join() === 'sdxl/safe.safetensors', 'flagged checkpoint hidden')
  assert(off.loras.map((lora) => lora.name).join() === 'sdxl/ink.safetensors', 'flagged LoRA hidden')
  assert(off.vaes.map((vae) => vae.name).join() === 'sdxl/anime.safetensors', 'flagged VAE hidden')
  assert(off.blocked?.map((option) => option.name).sort().join() === 'sdxl/lewd.safetensors,sdxl/odd.safetensors,sdxl/spicy.safetensors')
  const on = await catalogFor(true)
  assert(on.models.length === 2 && on.loras.length === 2 && on.vaes.length === 2 && !on.blocked?.length)
})

test('a saved hidden model/LoRA/VAE resolves invalid with the NSFW reason and is never substituted', async () => {
  const off = await catalogFor(false)
  const config = { engine: 'sdxl', model: 'sdxl/spicy.safetensors', loras: [{ kind: 'base' as const, name: 'sdxl/lewd.safetensors', strength: 0.7 }], vae: 'sdxl/odd.safetensors', clipSkip: null, edit: { use: 'generation' as const } }
  const active = resolveImageInference(config, () => off, prompting)
  assert(active.model.name === 'sdxl/spicy.safetensors', 'the saved name is kept, not replaced')
  assert(active.invalid?.map((problem) => problem.field).join() === 'model,lora,vae')
  assert(active.invalid!.every((problem) => problem.reason === HIDDEN_BY_NSFW_REASON))
  assert(inferenceProblem(active)?.reason === HIDDEN_BY_NSFW_REASON && inferenceProblem(active, true)?.field === 'model', 'edits on the same choice share it')
  assert(hiddenChoices(config, off).length === 3, 'the /config dialog requires new choices')
  const allowed = resolveImageInference({ ...config, model: 'sdxl/safe.safetensors', loras: [], vae: '' }, () => off, prompting)
  assert(!allowed.invalid && hiddenChoices({ ...config, model: 'sdxl/safe.safetensors', loras: [], vae: '' }, off).length === 0)
})

/** A fake Conductor job lane that keeps submitted jobs running until cancelled. */
function fakeConductor() {
  const cancelled: string[] = []
  const states = new Map<string, string>()
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: async (request) => {
    const parts = new URL(request.url).pathname.split('/').filter(Boolean).map(decodeURIComponent)
    const record = (id: string) => ({ id, workspaceId: 'w1', parentId: null, lane: 'comfyui', state: states.get(id) ?? 'running', queuedAt: 0, startedAt: 0, finishedAt: null, progress: null, error: null, retryable: false, collected: false })
    if (parts[0] === 'jobs' && parts.length === 1 && request.method === 'POST') {
      const body = await request.json() as { id: string }
      states.set(body.id, 'running')
      return Response.json(record(body.id))
    }
    if (parts[0] === 'jobs' && parts.length === 2) return states.has(parts[1]) ? Response.json(record(parts[1])) : Response.json({ error: { message: 'not found', code: 'not_found' } }, { status: 404 })
    if (parts[0] === 'jobs' && parts[2] === 'cancel') { cancelled.push(parts[1]); states.set(parts[1], 'cancelled'); return Response.json({ ok: true }) }
    return Response.json({ error: { message: 'unhandled', code: 'not_found' } }, { status: 404 })
  } })
  return { url: `http://127.0.0.1:${server.port!}`, cancelled, close: () => server.stop(true) }
}

function deps(conductorUrl: string, hidden: () => Set<string>): ImageRunDeps {
  process.env['AISTUDIO_CONDUCTOR_URL'] = conductorUrl
  process.env['AISTUDIO_CONDUCTOR_TOKEN'] = 'fixture-token'
  return {
 workspaceId: () => 'w1', seed: () => 1,
    policies: async () => ({ validation: { errorChars: 4000 } }) as never,
    loadWorkflow: async () => ({ name: 'fake', parameters: { model: { type: 'string' } }, outputs: { image: { node: '1', kind: 'images' } }, graph: {} }) as unknown as WorkflowDefinition,
    admit: async (models) => checkFor(hidden())(models),
  }
}

function request(model: string, failed: { error: string | null } = { error: null }): ImageRunRequest {
  const parameters = { model, prompt: 'a cat' }
  return {
    ownerId: `owner-${model.split('/').pop()}`, outputId: 'step-1', kind: 'generate', models: runModels(parameters),
    input: async () => ({ workflow: 'fake', parameters: { model } }),
    complete: async () => {},
    fail: async (_status, error) => { failed.error = error },
  }
}

test('a run naming a hidden model is refused at admission, before anything is submitted', async () => {
  const conductor = fakeConductor()
  try {
    const runs = createImageRuns(deps(conductor.url, () => new Set(['sdxl/spicy.safetensors'])))
    let refused: string | null = null
    await runs.start(request('sdxl/spicy.safetensors')).catch((error: Error) => { refused = error.message })
    assert(refused !== null && (refused as string).startsWith(HIDDEN_BY_NSFW_REASON), `refused: ${refused}`)
    assert(!runs.running('owner-spicy.safetensors'))
  } finally { await conductor.close() }
})

test('turning NSFW off cancels the workspace\'s runs on now-hidden models with the reason, and announces library.changed', async () => {
  const conductor = fakeConductor()
  let hidden = new Set<string>()
  const published: { scope: string; topic: string }[] = []
  let listener: ((event: HubEvent) => void) | null = null
  const enforcer = createModelPolicyEnforcer({
    hiddenNames: async () => hidden, inWorkspace: (_storeId, fn) => fn(),
    publish: ((scope: string, topic: string) => { published.push({ scope, topic }); return {} }) as never,
    subscribe: ((_scope: string, _after: unknown, next: (event: HubEvent) => void) => { listener = next; return { kind: 'replay', events: [], unsubscribe: () => { listener = null } } }) as never,
  })
  try {
    const runs = createImageRuns({ ...deps(conductor.url, () => hidden), watch: (workspaceId) => enforcer.watch(workspaceId) })
    enforcer.onBlocked('test', (workspaceId, blocked) => runs.cancelBlocked(workspaceId, blocked))
    const spicyFailure = { error: null as string | null }
    const spicy = await runs.start(request('sdxl/spicy.safetensors', spicyFailure))
    const safe = await runs.start(request('sdxl/safe.safetensors'))
    await waitFor(() => runs.list().every((job) => job.phase === 'running'), 1000).catch(() => { throw new Error(JSON.stringify(runs.list())) })
    await new Promise((resolve) => setTimeout(resolve, 20))
    assert(listener !== null, 'the workspace settings are followed once a run starts')

    hidden = new Set(['sdxl/spicy.safetensors'])
    listener!({ scope: 'workspace:w1', topic: 'settings.changed', seq: 1, at: 0, payload: { ids: ['workspace/settings'] } })
    const job = await spicy.finished
    assert(job.phase === 'cancelled' && job.error?.startsWith(HIDDEN_BY_NSFW_REASON), `cancelled with the reason: ${job.phase} ${job.error}`)
    assert(spicyFailure.error?.startsWith(HIDDEN_BY_NSFW_REASON), 'the reason is recorded on the output')
    await waitFor(() => conductor.cancelled.length > 0).catch(() => {})
    assert(conductor.cancelled.includes('owner-spicy.safetensors:step-1'), `the Conductor job is cancelled: ${conductor.cancelled}`)
    assert(runs.running('owner-safe.safetensors'), 'runs on allowed models continue')
    await waitFor(() => published.some((event) => event.scope === 'workspace:w1' && event.topic === 'library.changed'))
    await runs.cancel('owner-safe.safetensors')
    await safe.finished
  } finally { enforcer.stop(); await conductor.close() }
})

test('LLM models are never gated: only image loader names can be refused', async () => {
  const enforcer = createModelPolicyEnforcer({
    hiddenNames: async () => new Set(['sdxl/spicy.safetensors']), inWorkspace: (_storeId, fn) => fn(),
    publish: (() => ({})) as never, subscribe: (() => ({ kind: 'replay', events: [], unsubscribe: () => {} })) as never,
  })
  assert(await enforcer.refusal(['llm/Qwen3.8-Flash-Next/model.gguf']) === null)
  assert(await enforcer.refusal([]) === null)
  assert((await enforcer.refusal(['sdxl/spicy.safetensors']))?.startsWith(HIDDEN_BY_NSFW_REASON))
})
