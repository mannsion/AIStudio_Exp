import { test } from 'bun:test'
import { createImageRuns, type ImageRunDeps, type ImageRunRequest, type SavedImage } from '../../src/server/image-runs/runner.ts'
import type { WorkflowDefinition } from '../../src/server/comfy/workflows.ts'
import type { FileStore } from '../../src/server/storage/file-store.ts'

/** The runner's vision step: it runs after `complete`/`collect` returned pictures, with their bytes, and never fails the run. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const PNG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130])
const STORE = { key: 'fake' } as FileStore

/** A fake Conductor holding one finished job with its output. */
function fakeConductor() {
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', idleTimeout: 0, fetch: (request) => {
    const parts = new URL(request.url).pathname.split('/').filter(Boolean).map(decodeURIComponent)
    if (parts[0] === 'jobs' && parts.length === 2) {
      return Response.json({ id: parts[1], workspaceId: 'w1', parentId: null, lane: 'comfyui', state: 'done', queuedAt: 0, startedAt: 0, finishedAt: Date.now(), progress: null, error: null, retryable: false, collected: false, outputs: [{ index: 0, filename: 'a.png', subfolder: '', type: 'temp' }] })
    }
    if (parts[0] === 'jobs' && parts[2] === 'output') return new Response(PNG as Uint8Array<ArrayBuffer>, { headers: { 'content-type': 'image/png' } })
    return Response.json({ error: { message: 'unhandled', code: 'not_found' } }, { status: 404 })
  } })
  process.env['AISTUDIO_CONDUCTOR_URL'] = `http://127.0.0.1:${server.port!}`
  process.env['AISTUDIO_CONDUCTOR_TOKEN'] = 'fixture-token'
  return { close: () => server.stop(true) }
}

function setup(vision: ImageRunDeps['vision']) {
  const stages: string[] = []
  const deps: ImageRunDeps = {
    workspaceId: () => 'w1',
    policies: async () => ({ validation: { errorChars: 4000 } }) as never,
    loadWorkflow: async () => ({ name: 'fake', parameters: {}, outputs: { image: { node: '1', kind: 'images' } }, graph: {} }) as WorkflowDefinition,
    seed: () => 1,
    announce: (_workspace, job) => { if (stages.at(-1) !== job.stage) stages.push(job.stage) },
    vision,
  }
  return { runs: createImageRuns(deps), stages }
}

const request = (overrides: Partial<ImageRunRequest> = {}): ImageRunRequest => ({
  ownerId: 'o1', outputId: 's1', kind: 'generate',
  input: async () => ({ workflow: 'fake', parameters: {} }),
  complete: async () => ({ store: STORE, path: 'images/a/image.png' }),
  fail: async () => {},
  ...overrides,
})

test('the vision step runs after complete with the saved picture and its bytes, as the last stage', async () => {
  const conductor = fakeConductor()
  try {
    let seen: { saved: SavedImage[]; bytes: Uint8Array | null; workspaceId: string } | null = null
    const { runs, stages } = setup(async (saved, options) => { seen = { saved, bytes: options.bytes, workspaceId: options.workspaceId } })
    const job = await (await runs.reattach(request(), {}))!.finished
    assert(job.phase === 'complete')
    assert(seen !== null, 'the vision step ran')
    const { saved, bytes, workspaceId } = seen as { saved: SavedImage[]; bytes: Uint8Array | null; workspaceId: string }
    assert(saved.length === 1 && saved[0].path === 'images/a/image.png' && saved[0].store === STORE)
    assert(bytes?.length === PNG.length && workspaceId === 'w1')
    assert(stages.indexOf('Reading the picture') > stages.indexOf('Saving the image') && stages.at(-1) === 'Done', stages.join(' > '))
  } finally { await conductor.close() }
})

test('a failing vision step never fails the run', async () => {
  const conductor = fakeConductor()
  try {
    const { runs } = setup(async () => { throw new Error('the service is down') })
    const job = await (await runs.reattach(request(), {}))!.finished
    assert(job.phase === 'complete' && job.error === null, `${job.phase} ${job.error}`)
  } finally { await conductor.close() }
})

test('runs that return no pictures skip the vision step; collect passes many pictures without bytes', async () => {
  const conductor = fakeConductor()
  try {
    let calls = 0
    const none = setup(async () => { calls++ })
    assert((await (await none.runs.reattach(request({ complete: async () => {} }), {}))!.finished).phase === 'complete' && calls === 0, 'nothing returned, nothing read')
    let many: { count: number; bytes: Uint8Array | null } | null = null
    const collected = setup(async (saved, options) => { many = { count: saved.length, bytes: options.bytes } })
    const job = await (await collected.runs.reattach(request({
      ownerId: 'o2', complete: undefined,
      collect: async () => [{ store: STORE, path: 'a.png' }, { store: STORE, path: 'b.png' }],
    }), {}))!.finished
    assert(job.phase === 'complete')
    assert((many as { count: number; bytes: Uint8Array | null } | null)?.count === 2 && (many as { bytes: Uint8Array | null } | null)?.bytes === null)
  } finally { await conductor.close() }
})
