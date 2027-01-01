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
import { createEditStore } from '../../src/plugins/image-edit/server/edit-store.ts'
import { createEditJobs, type EditJobDeps } from '../../src/plugins/image-edit/server/edit-jobs.ts'
import type { EditRequest, EditWork } from '../../src/plugins/image-edit/contracts/types.ts'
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

/** The queue over a disk store and a fake Conductor; `concurrency` is the workspace's `edit.concurrency`. */
async function withJobs(run: (ctx: { store: ReturnType<typeof createEditStore>; jobs: ReturnType<typeof createEditJobs>; conductor: ReturnType<typeof startFakeConductor>; boardId: string; stacks: { id: string; original: string }[] }) => Promise<void>, options: { concurrency?: number; conductor?: Parameters<typeof startFakeConductor>[0]; deps?: Partial<EditJobDeps> } = {}) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-edit-jobs-test-'))
  const policies: AppPolicies = { ...TEST_POLICIES, edit: { ...TEST_POLICIES.edit, concurrency: options.concurrency ?? 2 } }
  const conductor = startFakeConductor({ output: RESULT, ...options.conductor })
  try {
    const store = createEditStore(createDiskFileStore(root), async () => policies)
    let seed = 100
    const jobs = createEditJobs({
      store, policies: async () => policies, inference: async () => recipeInference(), upscaler: async () => {},
 workspaceId: () => 'w-test', loadWorkflow: (name) => loadWorkflow(name, directory), seed: () => ++seed,
      ...options.deps,
    }, new Map(), new Map())
    const board = await store.createBoard({ name: 'Shots' })
    const stacks = []
    for (const name of ['a.png', 'b.png', 'c.png']) {
      const stack = await store.importImage(board.id, { png: png(512, 384), name, origin: { by: 'file', filename: name } })
      stacks.push({ id: stack.id, original: stack.original })
    }
    await run({ store, jobs, conductor, boardId: board.id, stacks })
  } finally {
    conductor.close()
    await rm(root, { recursive: true, force: true })
  }
}

const work = (stack: { id: string; original: string }, request: EditRequest, over: Partial<EditWork> = {}): EditWork => ({ stackId: stack.id, from: stack.original, request, by: 'agent', ...over })
const resize = (size = '32x24'): EditRequest => ({ operation: 'resize', size, fit: 'contain' })

test('queued work runs oldest first, a few at a time, after enqueue returns', () => withJobs(async ({ store, jobs, conductor, boardId, stacks }) => {
  const submittedAt: string[] = []
  const queued = await jobs.enqueue(boardId, stacks.map((stack) => work(stack, resize())))
  assert(queued.length === 3 && queued.every((item, index) => item.stackId === stacks[index].id))
  const state = await jobs.state(boardId)
  assert(state.running.length === 1 && state.queued === 2, `concurrency 1: ${JSON.stringify(state)}`)
  const finished = await jobs.idle(boardId, 20000)
  assert(finished.queued === 0 && finished.running.length === 0 && finished.failed === 0, JSON.stringify(finished))
  for (const item of queued) {
    const version = (await store.stack(boardId, item.stackId))!.versions.find((candidate) => candidate.id === item.versionId)!
    assert(version.status === 'complete' && version.image?.width === 8 && version.workflow === 'image-resize', JSON.stringify(version))
    assert(version.parameters.width === 32 && version.parameters.height === 24, 'the planned box is recorded')
    submittedAt.push(item.versionId)
  }
  assert(conductor.submitted.length === 3)
  assert(jobs.job(queued[0].versionId)?.phase === 'complete' && jobs.list().length === 3, 'each version is its own run')
}, { concurrency: 1 }))

test('a refused batch or a version not finished queues nothing', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  const many = Array.from({ length: TEST_POLICIES.edit.batchMax + 1 }, () => work(stacks[0], resize()))
  await rejects(() => jobs.enqueue(boardId, many), 'at most')
  await rejects(() => jobs.enqueue(boardId, [work(stacks[0], resize(), { from: 'missing' })]), 'no version')
  await rejects(() => jobs.enqueue(boardId, [work({ id: 'nope', original: '' }, resize())]), 'no stack')
  await rejects(() => jobs.enqueue(boardId, [work({ id: uuidv7(), original: '' }, resize())]), 'no stack')
  assert((await store.pending(boardId)).length === 0)
}))

test('a version that cannot be planned fails with its reason and the queue carries on; retry runs it again', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  const [bad, good] = await jobs.enqueue(boardId, [work(stacks[0], resize('huge')), work(stacks[1], resize())])
  await jobs.idle(boardId, 20000)
  const failed = (await store.stack(boardId, bad.stackId))!.versions.find((version) => version.id === bad.versionId)!
  assert(failed.status === 'failed' && failed.error?.includes('is none of them'), JSON.stringify(failed))
  assert((await store.stack(boardId, good.stackId))!.versions.find((version) => version.id === good.versionId)!.status === 'complete')
  assert((await jobs.state(boardId)).failed === 1)
  await jobs.retry(boardId, bad.stackId, bad.versionId)
  await jobs.idle(boardId, 20000)
  assert((await store.stack(boardId, bad.stackId))!.versions.find((version) => version.id === bad.versionId)!.status === 'failed', 'it still cannot be planned, but it ran again')
}, { concurrency: 1 }))

test('then replace makes the result the original and deletes the old one', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  const [item] = await jobs.enqueue(boardId, [work(stacks[0], resize(), { then: 'replace' })])
  await jobs.idle(boardId, 20000)
  const stack = (await store.stack(boardId, item.stackId))!
  assert(stack.original === item.versionId && stack.pick === item.versionId && stack.versions.length === 1, JSON.stringify(stack.versions.map((version) => version.id)))
  assert(stack.versions[0].parentId === null && await store.readImage(boardId, item.stackId, stacks[0].original) === null, 'the old original and its picture are gone')
}))

test('cancel stops running and waiting work of a board, a stack or a version', () => withJobs(async ({ store, jobs, conductor, boardId, stacks }) => {
  const queued = await jobs.enqueue(boardId, stacks.map((stack) => work(stack, resize())))
  assert(await jobs.cancel(boardId, { stackId: stacks[2].id }) === 1, 'one waiting version of one stack')
  assert(await jobs.cancel(boardId) === 2, 'the rest: one running, one waiting')
  const state = await jobs.idle(boardId, 20000)
  assert(state.queued === 0 && state.running.length === 0)
  for (const item of queued) {
    const version = (await store.stack(boardId, item.stackId))!.versions.find((candidate) => candidate.id === item.versionId)!
    assert(version.status === 'cancelled', `${version.status}`)
  }
  assert(conductor.submitted.length <= 1, 'only the first one ever reached ComfyUI')
}, { concurrency: 1, conductor: { hang: true } }))

test('resume picks up queued versions and puts a version left running back in the queue', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  const [first, second] = await store.addVersions(boardId, [
    { ...work(stacks[0], resize()), id: uuidv7() },
    { ...work(stacks[1], resize()), id: uuidv7() },
  ])
  await store.startVersion(boardId, stacks[1].id, second.id, { workflow: 'image-resize', parameters: {} })
  assert((await store.pending(boardId)).length === 2)
  await jobs.resume(boardId)
  await jobs.idle(boardId, 20000)
  for (const [stack, version] of [[stacks[0], first], [stacks[1], second]] as const) {
    assert((await store.stack(boardId, stack.id))!.versions.find((candidate) => candidate.id === version.id)!.status === 'complete')
  }
  assert((await store.pending(boardId)).length === 0)
}))

test('cancelAll stops a workspace\'s runs and leaves its waiting versions queued for the board to open again', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  await jobs.enqueue(boardId, stacks.map((stack) => work(stack, resize())))
  await jobs.cancelAll('The workspace closed.', 'w-test')
  await jobs.idle(boardId, 20000)
  const statuses = (await store.stacks(boardId)).map((summary) => summary.queued)
  assert(statuses.filter((queued) => queued > 0).length === 2, `two stay queued: ${statuses}`)
  await jobs.cancelAll('The workspace closed.', 'someone-else')
}, { concurrency: 1, conductor: { hang: true } }))

test('edits and fills plan on the board\'s engine and submit their instruction; a fill that keeps the shape is refused', () => withJobs(async ({ store, jobs, conductor, boardId, stacks }) => {
  const [edit, fill, same] = await jobs.enqueue(boardId, [
    work(stacks[0], { operation: 'edit', instruction: 'Make it night.' }),
    work(stacks[1], { operation: 'fill', instruction: 'Add sky above her.', size: '16:9' }),
    work(stacks[2], { operation: 'fill', instruction: 'Add sky.', size: 'same' }),
  ])
  await jobs.idle(boardId, 20000)
  const version = async (item: { stackId: string; versionId: string }) => (await store.stack(boardId, item.stackId))!.versions.find((candidate) => candidate.id === item.versionId)!
  const edited = await version(edit)
  assert(edited.status === 'complete' && edited.workflow === 'qwen-image-edit' && String(edited.parameters.prompt).includes('Make it night.'), JSON.stringify(edited))
  const filled = await version(fill)
  assert(filled.status === 'complete' && filled.parameters.extend === true && String(filled.parameters.prompt).includes('Add sky above her.'), JSON.stringify(filled))
  const refused = await version(same)
  assert(refused.status === 'failed' && refused.error?.includes('no new space'), JSON.stringify(refused))
  assert(conductor.submitted.length === 2)
}))

test('an enhancement fetches the upscaler first, then runs the redraw workflow at the target size without LoRAs', async () => {
  const stages: string[] = []
  const base = recipeInference()
  const inference = async () => ({ ...base, definition: { ...base.definition, workflows: { ...base.definition.workflows, enhance: 'qwen-image-enhance' } } })
  await withJobs(async ({ store, jobs, conductor, boardId, stacks }) => {
    const [item] = await jobs.enqueue(boardId, [work(stacks[0], { operation: 'enhance', size: '2x', fit: 'contain', strength: 0.3 }, { then: 'original' })])
    await jobs.idle(boardId, 20000)
    const version = (await store.stack(boardId, item.stackId))!.versions.find((candidate) => candidate.id === item.versionId)!
    assert(version.status === 'complete' && version.workflow === 'qwen-image-enhance', JSON.stringify(version))
    assert(version.parameters.width === 1024 && version.parameters.height === 768 && version.parameters.refine === true && version.parameters.denoise === 0.3, JSON.stringify(version.parameters))
    assert((version.parameters.loras as unknown[]).length === 0, 'no LoRAs')
    assert(stages.join() === 'upscaler', 'the upscaler was ensured once, before the run')
    assert(conductor.submitted.length === 1)
    assert((await store.stack(boardId, item.stackId))!.original === item.versionId, 'then original')
  }, { deps: { inference, upscaler: async () => { stages.push('upscaler') } } })
})

/** Deps that give the board's engine its enhance workflow and skip the upscaler download. */
const enhancing = () => {
  const base = recipeInference()
  return { inference: async () => ({ ...base, definition: { ...base.definition, workflows: { ...base.definition.workflows, enhance: 'qwen-image-enhance' } } }), upscaler: async () => {} }
}
const enhance = (over: Partial<Extract<EditRequest, { operation: 'enhance' }>> = {}): EditRequest => ({ operation: 'enhance', size: '2x', fit: 'contain', strength: 0.3, ...over })
const versionOf = async (store: ReturnType<typeof createEditStore>, boardId: string, stackId: string, versionId: string) =>
  (await store.stack(boardId, stackId))!.versions.find((version) => version.id === versionId)

test('an enhancement picks the art upscaler, and a target above the redraw cap redraws smaller then upscales again', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  const [art, big] = await jobs.enqueue(boardId, [work(stacks[0], enhance({ upscaler: 'art' })), work(stacks[1], enhance({ size: '8x' }))])
  await jobs.idle(boardId, 20000)
  const a = (await versionOf(store, boardId, art.stackId, art.versionId))!
  assert(a.parameters.upscaler === '4xHFA2k_ludvae_realplksr_dysample.safetensors' && a.parameters.second_pass === false, JSON.stringify(a.parameters))
  assert(a.parameters.refine_width === a.parameters.width && a.parameters.refine_height === a.parameters.height, 'a small target redraws at its own size')
  const b = (await versionOf(store, boardId, big.stackId, big.versionId))!
  assert(b.parameters.width === 4096 && b.parameters.height === 3072 && b.parameters.second_pass === true && b.parameters.refine === true, JSON.stringify(b.parameters))
  assert((b.parameters.refine_width as number) * (b.parameters.refine_height as number) <= 4.3e6 && b.parameters.upscaler === '4xRealWebPhoto_v4_dat2.safetensors', 'redrawn within the cap; the photo upscaler is the default, and recorded')
}, { deps: enhancing() }))

test('an enhancement is an improved version unless it becomes the original; it is never picked or edited', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  await rejects(() => jobs.enqueue(boardId, [work(stacks[0], enhance(), { then: 'pick' })]), 'not a version to work from')
  const [kept, original] = await jobs.enqueue(boardId, [work(stacks[0], enhance()), work(stacks[1], enhance(), { then: 'original' })])
  await jobs.idle(boardId, 20000)
  assert((await versionOf(store, boardId, kept.stackId, kept.versionId))!.improved === true)
  assert((await versionOf(store, boardId, original.stackId, original.versionId))!.improved === false)
  const summary = (await store.stacks(boardId)).find((item) => item.id === kept.stackId)!
  assert(summary.improved === 1 && summary.versions === 1, JSON.stringify(summary))
  await rejects(() => jobs.enqueue(boardId, [{ ...work(stacks[0], resize()), from: kept.versionId }]), 'cannot be edited')
  await rejects(() => jobs.enqueue(boardId, [work(stacks[1], { operation: 'edit', instruction: 'Night.', reference: { stackId: kept.stackId, versionId: kept.versionId } })]), 'cannot be edited')
}, { deps: enhancing() }))

test('queueing other work on a picture cancels its queued improved versions and removes the finished ones', () => withJobs(async ({ store, jobs, boardId, stacks }) => {
  const [done] = await jobs.enqueue(boardId, [work(stacks[0], enhance())])
  await jobs.idle(boardId, 20000)
  assert((await versionOf(store, boardId, done.stackId, done.versionId))?.status === 'complete')
  const [waiting] = await jobs.enqueue(boardId, [work(stacks[0], enhance({ strength: 0 }))])
  await jobs.enqueue(boardId, [work(stacks[0], resize())])
  await jobs.idle(boardId, 20000)
  const after = (await store.stack(boardId, done.stackId))!
  assert(!after.versions.some((version) => version.improved && version.status === 'complete'), 'no finished improved version is left')
  assert(await versionOf(store, boardId, done.stackId, done.versionId) === undefined && await store.readImage(boardId, done.stackId, done.versionId) === null, 'the finished one is gone with its picture')
  const late = await versionOf(store, boardId, waiting.stackId, waiting.versionId)
  assert(!late || late.status === 'cancelled', 'the waiting one was cancelled')
  assert(after.versions.some((version) => version.operation === 'resize' && version.status === 'complete'))
}, { deps: enhancing(), concurrency: 1 }))
