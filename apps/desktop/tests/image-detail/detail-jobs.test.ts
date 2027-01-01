import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { TEST_POLICIES } from '../support/settings.ts'
import { startFakeConductor } from '../support/fake-conductor.ts'
import { recipeInference } from '../support/agent-docs.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { loadWorkflow } from '../../src/server/comfy/workflows.ts'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import { createDetailStore } from '../../src/plugins/image-edit/server/detail/detail-store.ts'
import { createDetailJobs, type DetailJobDeps } from '../../src/plugins/image-edit/server/detail/detail-jobs.ts'
import type { DetailRequest, DetailSession } from '../../src/plugins/image-edit/contracts/detail.ts'
import type { MovePlan } from '../../src/lib/image-inference/moves.ts'
import type { AppPolicies } from '../../src/lib/policies/schema.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, match?: string) {
  try { await operation() } catch (error) {
    if (match) assert(error instanceof Error && error.message.includes(match), String(error))
    return error
  }
  throw new Error('Expected operation to reject')
}

const png = (width: number, height: number) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(100) })
const RESULT = png(8, 6)
const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
const file = (name: string) => ({ by: 'file' as const, filename: name })

type Context = {
  store: ReturnType<typeof createDetailStore>
  jobs: ReturnType<typeof createDetailJobs>
  sessionId: string
  main: string
  hat: string
  car: string
  /** the picture names each submitted run uploaded (image, reference, reference_2 …, control_image) */
  uploads: string[][]
  stages: string[]
  seen: string[]
  concurrency: (value: number) => void
}

/** The queue over a disk store and a fake Conductor, with a session holding a main picture and two references (hat, car). */
async function withJobs(run: (ctx: Context) => Promise<void>, options: { concurrency?: number; deps?: Partial<DetailJobDeps> } = {}) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-detail-jobs-test-'))
  let concurrency = options.concurrency ?? 2
  const policies = async (): Promise<AppPolicies> => ({ ...TEST_POLICIES, edit: { ...TEST_POLICIES.edit, concurrency } })
  const uploads: string[][] = []
  const stages: string[] = []
  const seen: string[] = []
  const conductor = startFakeConductor({ output: RESULT, onSubmit: ({ images }) => { uploads.push(images.map((image) => image.name)) } })
  try {
    const store = createDetailStore(createDiskFileStore(root), policies)
    let seed = 100
    const jobs = createDetailJobs({
      store, policies, inference: async () => recipeInference(), upscaler: async () => {}, stage: async (_label, stage) => { stages.push(stage) },
      vision: async (saved) => { seen.push(...saved.map((item) => item.path)) },
      workspaceId: () => 'w-test', loadWorkflow: (name) => loadWorkflow(name, directory), seed: () => ++seed,
      ...options.deps,
    }, new Map(), new Map())
    const session = await store.createSession({ name: 'Hat test' })
    const main = await store.importImage(session.id, { png: png(512, 384), name: 'man.png', origin: file('man.png'), role: 'main' })
    const hat = await store.importImage(session.id, { png: png(64, 64), name: 'hat', origin: file('hat.png'), role: 'reference' })
    const car = await store.importImage(session.id, { png: png(96, 64), name: 'car', origin: file('car.png'), role: 'reference' })
    await run({
      store, jobs, sessionId: session.id, main: main.versionId!, hat: hat.referenceId!, car: car.referenceId!, uploads, stages, seen,
      concurrency: (value) => { concurrency = value },
    })
  } finally {
    conductor.close()
    await rm(root, { recursive: true, force: true })
  }
}

const versionOf = async (ctx: Context, versionId: string) => (await ctx.store.session(ctx.sessionId))!.versions.find((version) => version.id === versionId)!
const edit = (instruction: string, over: Partial<Extract<DetailRequest, { operation: 'edit' }>> = {}): DetailRequest => ({ operation: 'edit', instruction, ...over })

test('an edit plans its references as image 2, 3… in order of first mention and uploads them in the workflow\'s inputs', () => withJobs(async (ctx) => {
  const { versionIds: [id] } = await ctx.jobs.enqueue(ctx.sessionId, { request: edit('Park {{car}} by the house and put {{hat}} on the man.'), by: 'user' })
  const state = await ctx.jobs.idle(ctx.sessionId, 20000)
  assert(state.queued === 0 && state.running.length === 0 && state.failed === 0, JSON.stringify(state))
  const version = await versionOf(ctx, id)
  assert(version.status === 'complete' && version.workflow === 'qwen-image-edit' && version.parentId === ctx.main, JSON.stringify(version))
  const prompt = String(version.parameters.prompt)
  assert(prompt.includes('Park <image2> by the house and put <image3> on the man.') && !prompt.includes('{{'), prompt)
  assert(version.used.map((item) => item.name).join() === 'car,hat' && version.used[0].id === ctx.car, JSON.stringify(version.used))
  assert(ctx.uploads.length === 1 && ['image', 'reference', 'reference_2'].every((name) => ctx.uploads[0].includes(name)) && !ctx.uploads[0].includes('reference_3'), JSON.stringify(ctx.uploads))
  assert((await ctx.store.session(ctx.sessionId))!.main === id, 'a single edit of the main picture becomes main')
  assert(ctx.seen.length === 1 && ctx.seen[0].endsWith(`versions/${id}.png`), `vision read the saved version: ${ctx.seen}`)
  assert(ctx.jobs.job(id)?.phase === 'complete')
}))

test('keep identity runs the consistency workflow, and a new size with it is refused before anything is queued', () => withJobs(async (ctx) => {
  const { versionIds: [id] } = await ctx.jobs.enqueue(ctx.sessionId, { request: edit('Fix the light on {{hat}}.', { keepIdentity: true }), by: 'agent' })
  await ctx.jobs.idle(ctx.sessionId, 20000)
  const version = await versionOf(ctx, id)
  assert(version.status === 'complete' && version.workflow === 'qwen-image-edit-consistency' && version.by === 'agent', JSON.stringify(version))
  assert(ctx.uploads[0].includes('reference'))
  const before = (await ctx.store.session(ctx.sessionId))!.versions.length
  await rejects(() => ctx.jobs.enqueue(ctx.sessionId, { request: edit('Fix it.', { keepIdentity: true, size: '16:9' }), by: 'user' }), 'own shape')
  assert((await ctx.store.session(ctx.sessionId))!.versions.length === before)
}))

test('a count queues variations with their own seeds and leaves the main picture to be picked', () => withJobs(async (ctx) => {
  const { versionIds } = await ctx.jobs.enqueue(ctx.sessionId, { request: edit('Make it dusk.'), count: 3, by: 'user' })
  assert(versionIds.length === 3)
  await ctx.jobs.idle(ctx.sessionId, 20000)
  const versions = await Promise.all(versionIds.map((id) => versionOf(ctx, id)))
  assert(versions.every((version) => version.status === 'complete' && version.batch === versions[0].batch && version.batch !== null))
  assert(new Set(versions.map((version) => version.parameters.seed)).size === 3, 'each variation draws its own seed')
  assert((await ctx.store.session(ctx.sessionId))!.main === ctx.main)
  await rejects(() => ctx.jobs.enqueue(ctx.sessionId, { request: { operation: 'resize', size: '2x', fit: 'contain' }, count: 2, by: 'user' }), 'Only an edit or a move')
}))

test('an unknown {{name}}, more than seven references and a missing main picture are refused with a sentence', async () => {
  await withJobs(async (ctx) => {
    await rejects(() => ctx.jobs.enqueue(ctx.sessionId, { request: edit('Put {{cap}} on him.'), by: 'user' }), 'There is no reference named "cap". The references are: hat, car.')
    assert((await ctx.store.session(ctx.sessionId))!.versions.length === 1, 'nothing was queued')
    await rejects(() => ctx.jobs.enqueue(ctx.sessionId, { from: uuidv7(), request: edit('Night.'), by: 'user' }), 'no version')
    const empty = await ctx.store.createSession({ name: 'Empty' })
    await rejects(() => ctx.jobs.enqueue(empty.id, { request: edit('Night.'), by: 'user' }), 'no main picture')
  })
})

test('a move runs the shared recipe: its words, LoRAs, stages, references and control', () => {
  const plans: Record<string, MovePlan> = {
    outfit: { instruction: 'Dress the person in <image1> in the cap shown in <image2>.', loras: [{ name: 'qwen-2.1/outfit.safetensors', strength: 1 }], stages: ['qwen-image-outfit'], references: ['hat'], control: null, size: null, label: 'Outfit: cap' },
    pose: { instruction: 'Redraw this picture with the person in the pose of the control picture.', loras: [], stages: [], references: [], control: { type: 'pose', from: 'car', strength: 1 }, size: null, label: 'Pose' },
    extend: { instruction: 'Continue the scene.', loras: [], stages: [], references: [], control: null, size: { value: '16:9', fit: 'extend' }, label: 'Extend to 16:9' },
  }
  const move = (request: { move: string }) => plans[request.move]
  return withJobs(async (ctx) => {
    const run = async (name: 'outfit' | 'pose' | 'extend', move: DetailRequest) => {
      const { versionIds: [id] } = await ctx.jobs.enqueue(ctx.sessionId, { request: move, from: ctx.main, by: 'agent' })
      await ctx.jobs.idle(ctx.sessionId, 20000)
      const version = await versionOf(ctx, id)
      assert(version.status === 'complete' && version.label === plans[name].label && version.operation === 'move', JSON.stringify(version))
      return version
    }
    const outfit = await run('outfit', { operation: 'move', move: { move: 'outfit', from: 'hat', what: 'the cap' } })
    assert(String(outfit.parameters.prompt).includes('shown in <image2>') && outfit.used.map((item) => item.name).join() === 'hat')
    assert(JSON.stringify(outfit.parameters.loras).includes('qwen-2.1/outfit.safetensors') && ctx.stages.join() === 'qwen-image-outfit', 'the move\'s LoRA comes with its stage, fetched first')
    assert(ctx.uploads[0].includes('reference') && !ctx.uploads[0].includes('control_image'))
    const pose = await run('pose', { operation: 'move', move: { move: 'pose', from: 'car' } })
    assert(pose.workflow === 'qwen-image-edit-control' && pose.used.length === 0, JSON.stringify(pose.workflow))
    assert(ctx.uploads[1].includes('control_image') && !ctx.uploads[1].includes('reference'), 'the followed reference travels as the control picture, not as a slot')
    const extend = await run('extend', { operation: 'move', move: { move: 'extend', aspect: '16:9' } })
    assert(extend.parameters.extend === true, JSON.stringify(extend.parameters))
  }, { deps: { move: move as unknown as DetailJobDeps['move'] } })
})

test('a move naming a reference the session lacks is refused before anything is queued', () => {
  const unknown: MovePlan = { instruction: 'Dress <image2>.', loras: [], stages: [], references: ['cap'], control: null, size: null, label: 'Outfit' }
  return withJobs(async (ctx) => {
    await rejects(() => ctx.jobs.enqueue(ctx.sessionId, { request: { operation: 'move', move: { move: 'outfit', from: 'cap', what: 'x' } }, by: 'user' }), 'no reference named "cap"')
  }, { deps: { move: () => unknown } })
})

test('a queued version keeps the names it was queued with; a reference removed since fails that version with a sentence; cancel stops waiting work', () => withJobs(async (ctx) => {
  const { versionIds: [renamed] } = await ctx.jobs.enqueue(ctx.sessionId, { request: edit('Put {{hat}} on him.'), by: 'user' })
  const { versionIds: [removed] } = await ctx.jobs.enqueue(ctx.sessionId, { request: edit('Park {{car}} outside.'), by: 'user' })
  const { versionIds: [stopped] } = await ctx.jobs.enqueue(ctx.sessionId, { request: edit('Night.'), by: 'user' })
  assert((await ctx.jobs.state(ctx.sessionId)).queued === 3, 'nothing runs while the queue has no room')
  await ctx.store.renameReference(ctx.sessionId, ctx.hat, 'cap')
  await ctx.store.removeReference(ctx.sessionId, ctx.car)
  assert(await ctx.jobs.cancel(ctx.sessionId, [stopped]) === 1)
  ctx.concurrency(2)
  await ctx.jobs.resume(ctx.sessionId)
  await ctx.jobs.idle(ctx.sessionId, 20000)
  const first = await versionOf(ctx, renamed)
  assert(first.status === 'complete' && String(first.parameters.prompt).includes('Put <image2> on him.') && first.used[0].name === 'hat', JSON.stringify(first))
  const second = await versionOf(ctx, removed)
  assert(second.status === 'failed' && second.error?.includes('car') && second.error.includes('removed'), JSON.stringify(second))
  assert((await versionOf(ctx, stopped)).status === 'cancelled')
  await ctx.jobs.retry(ctx.sessionId, stopped)
  await ctx.jobs.idle(ctx.sessionId, 20000)
  assert((await versionOf(ctx, stopped)).status === 'complete')
}, { concurrency: 0 }))

test('resize runs without a model and the result is the next version', () => withJobs(async (ctx) => {
  const { versionIds: [id] } = await ctx.jobs.enqueue(ctx.sessionId, { request: { operation: 'resize', size: '32x24', fit: 'contain' }, by: 'user' })
  await ctx.jobs.idle(ctx.sessionId, 20000)
  const version = await versionOf(ctx, id)
  assert(version.status === 'complete' && version.workflow === 'image-resize' && version.parameters.width === 32 && version.parameters.height === 24, JSON.stringify(version))
  const session: DetailSession = (await ctx.store.session(ctx.sessionId))!
  assert(session.main === id)
}))
