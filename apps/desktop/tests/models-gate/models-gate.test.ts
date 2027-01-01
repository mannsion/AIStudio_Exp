import { tmpdir } from 'node:os'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { createModelsGate, type GateConfiguration } from '../../src/server/models-gate/gate.ts'
import { createWeightroomClient, type EnsureItem, type Job } from '../../src/server/weightroom/client.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
type ModelFile = { name: string; remotePath: string; sha256: string; format: string; role: string; size: number }
const modelFile = (name: string, hash = 'a'.repeat(64)): ModelFile => ({ name, remotePath: name, sha256: hash, format: 'safetensors', role: 'model', size: 1024 })

/** The real app client calls this isolated HTTP fixture; no user library or credentials are used. */
function fakeWeightroom() {
  const library = new Map<string, { id: string; links: EnsureItem['link'][]; kind: string; target?: string; files: ModelFile[] }>()
  const jobs: Job[] = []
  let ensures = 0, downloads = 0, closed = false
  const keyOf = (link: EnsureItem['link']) => `${link.view}:${link.folder}/${link.name}`
  function enqueue(item: EnsureItem) {
    const job: Job = { id: `job-${jobs.length + 1}`, type: 'download', state: 'queued', title: item.link.name,
      params: { ref: item.ref, link: item.link }, modelIds: [], createdAt: new Date(Date.now() + jobs.length).toISOString(),
      progress: { stage: 'queued', bytesDone: 0, bytesTotal: null, filesDone: 0, filesTotal: null, speed: 0, eta: null } }
    jobs.push(job); return job
  }
  const server = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, fetch: async (request) => {
    const url = new URL(request.url)
    if (request.headers.get('authorization') !== 'Bearer fixture-token') return new Response(null, { status: 401 })
    if (url.pathname === '/api/ensure') {
      const body = await request.json() as { models: EnsureItem[]; dryRun?: boolean }
      if (!body.dryRun) ensures++
      return Response.json({ items: body.models.map((item) => {
        const present = library.get(keyOf(item.link))
        if (present) return { ref: item.ref, link: item.link, state: 'present', modelId: present.id }
        const pending = jobs.find((job) => ['queued', 'running', 'paused'].includes(job.state) && (job.params as { ref: string }).ref === item.ref && keyOf((job.params as { link: EnsureItem['link'] }).link) === keyOf(item.link))
        if (pending) return { ref: item.ref, link: item.link, state: 'queued', jobId: pending.id }
        if (body.dryRun) return { ref: item.ref, link: item.link, state: 'missing' }
        return { ref: item.ref, link: item.link, state: 'queued', jobId: enqueue(item).id }
      }) })
    }
    if (url.pathname === '/api/downloads') { downloads++; return Response.json(enqueue(await request.json())) }
    if (url.pathname === '/api/jobs') return Response.json(jobs.filter((job) => !url.searchParams.get('state') || url.searchParams.get('state')!.split(',').includes(job.state)))
    if (url.pathname === '/api/models') {
      const items = [...library.values()].filter((record) => (!url.searchParams.get('view') || record.links[0].view === url.searchParams.get('view')) && (!url.searchParams.get('target') || record.target === url.searchParams.get('target')))
      return Response.json({ items, total: items.length, facets: {} })
    }
    if (url.pathname.startsWith('/api/models/')) return Response.json({ record: [...library.values()].find((record) => record.id === url.pathname.split('/').pop()) })
    return new Response(null, { status: 404 })
  } })
  return { url: `http://127.0.0.1:${server.port!}`, jobs,
    get ensures() { return ensures }, get downloads() { return downloads },
    install(placement: EnsureItem['link'], options: { target?: string; files?: ModelFile[] } = {}) { library.set(keyOf(placement), { id: `model-${library.size + 1}`, links: [placement], kind: 'checkpoint', target: options.target, files: options.files ?? [modelFile(placement.name)] }) },
    advance(job: Job, state: Job['state'], error?: string) { job.state = state; job.error = error; job.progress = { ...job.progress, stage: state, bytesDone: 250, bytesTotal: 1000, speed: 100, eta: 7.5 }; if (state === 'done') this.install((job.params as { link: EnsureItem['link'] }).link) },
    close: async () => { if (!closed) { closed = true; await server.stop(true) } },
  }
}

async function fixture(run: (f: { gate: ReturnType<typeof createModelsGate>; weightroom: ReturnType<typeof fakeWeightroom>; config: GateConfiguration }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-models-'))
  const paths = { root, comfyModels: join(root, 'comfy.json') }
  await writeFile(paths.comfyModels, JSON.stringify({ stages: { image: [{ title: 'Image DiT', ref: 'hf:org/image@1:dit.safetensors', as: 'diffusion_models/dit.safetensors' }], sdxl: [{ title: 'Standard VAE', ref: 'hf:org/vae@1:vae.safetensors', as: 'vae/sdxl/vae.safetensors' }] } }), 'utf8')
  const weightroom = fakeWeightroom()
  const config: GateConfiguration = { revision: 'fixture-1' }
  const gate = createModelsGate({ paths: () => paths, weightroom: createWeightroomClient(async () => ({ baseUrl: weightroom.url, token: 'fixture-token', tokenProblem: null }), fetch, async () => TEST_POLICIES), configuration: async () => structuredClone(config), catalog: async () => TEST_CATALOG, policies: async () => TEST_POLICIES })
  try { await run({ gate, weightroom, config }) }
  finally { await gate.dispose(); await weightroom.close(); await rm(root, { recursive: true, force: true }) }
}

const image = { groups: ['image' as const] }
test('observing a group has no side effects and an empty set needs nothing', () => fixture(async ({ gate, weightroom }) => {
  const status = await gate.status(image)
  assert(status.models.length === 1 && status.models[0].title === 'Image DiT' && status.models[0].state === 'missing' && !status.ready)
  assert(!status.problems.length && !weightroom.ensures && !weightroom.jobs.length)
  assert((await gate.status({ groups: [] })).ready)
}))
test('plugin image requirements pull only the image stage', () => fixture(async ({ gate, weightroom }) => {
  const status = await gate.start(image)
  assert(!status.problems.length && status.models.length === 1 && status.models[0].title === 'Image DiT')
  weightroom.advance(weightroom.jobs[0], 'done')
  assert((await gate.status(image)).ready)
}))
test('concurrent preparation downloads once; paused jobs stay paused and failed ones retry only explicitly', () => fixture(async ({ gate, weightroom }) => {
  await Promise.all([gate.start(image), gate.start(image)])
  assert(weightroom.jobs.length === 1)
  weightroom.advance(weightroom.jobs[0], 'paused'); await gate.start(image)
  assert((await gate.status(image)).models[0].state === 'paused' && weightroom.jobs.length === 1)
  weightroom.advance(weightroom.jobs[0], 'failed', 'Checksum mismatch')
  assert((await gate.status(image)).models[0].error === 'Checksum mismatch')
  await gate.start(image)
  assert(weightroom.jobs.length === 2)
}))
test('an installation admitted for older settings cannot acquire models', () => fixture(async ({ gate, config, weightroom }) => {
  config.revision = 'changed-after-admission'
  let denied = false
  try { await gate.start(image, { expectedRevision: 'fixture-1' }) } catch { denied = true }
  assert(denied && !weightroom.jobs.length && !weightroom.ensures)
}))
test('installed image engines require their standard companion stage', () => fixture(async ({ gate, weightroom }) => {
  assert((await gate.status(image)).models.length === 1)
  weightroom.install({ view: 'comfyui', folder: 'checkpoints', name: 'sdxl/model.safetensors' }, { target: 'comfyui/sdxl-illustrious' })
  assert((await gate.start(image)).models.some((model) => model.title === 'Standard VAE'))
  const job = weightroom.jobs.find((job) => (job.params as { link: EnsureItem['link'] }).link.folder === 'vae')!
  weightroom.advance(job, 'running')
  const stage = await gate.stage('sdxl', false)
  assert(stage[0].state === 'downloading' && stage[0].progress?.bytesDone === 250)
}))
test('unavailable library never reports ready', () => fixture(async ({ gate, weightroom }) => {
  await weightroom.close()
  const status = await gate.status(image)
  assert(!status.weightroom.ok && !status.ready && status.models.every((model) => model.state === 'unknown'))
}))
