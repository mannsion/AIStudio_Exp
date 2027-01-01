import { tmpdir } from 'node:os'
import { readdirSync } from 'node:fs'
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES, TEST_CATALOG, TEST_CREATION_SETTINGS, testWorkspaceConfiguration } from '../support/settings.ts'
import { defaultStoredPicture } from '../../src/lib/pictures/carry.ts'
import { join } from 'node:path'
import { findRepositoryPath } from '../../src/server/workspace-root.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { loadWorkflow } from '../../src/server/comfy/workflows.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createScratchJobs, type ScratchJobDeps } from '../../src/plugins/image-edit/make/server/session-jobs.ts'
import { wantsEdit } from '../../src/plugins/image-edit/make/server/agent/rate.ts'
import { INERT_DIFFERENCE, samePicture } from '../../src/plugins/image-edit/make/server/agent/lora-search.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import { mergeTrees } from '../../src/components/tree/types.ts'
import { defaultInference, QWEN_ENGINE, recipeInference } from '../support/agent-docs.ts'
import { startFakeConductor } from '../support/fake-conductor.ts'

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

async function tempDir(run: (root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-scratchpad-test-'))
  try { await run(root) } finally { await rm(root, { recursive: true, force: true }) }
}

/** Smallest complete PNG (1×1). */
const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='), (c) => c.charCodeAt(0))
const agent = { by: 'agent' as const, request: 'Show me a lighthouse in a storm', messageId: null, model: 'test / model' }

function fakeDeps(root: string, overrides: Partial<ScratchJobDeps> = {}, conductorOptions: Parameters<typeof startFakeConductor>[0] = {}): ScratchJobDeps & { submitted: unknown[]; uploads: string[]; conductor: ReturnType<typeof startFakeConductor> } {
  const uploads: string[] = []
  const conductor = startFakeConductor({ output: PNG, ...conductorOptions, onSubmit: (input) => { for (const image of input.images) uploads.push(image.name); conductorOptions.onSubmit?.(input) } })
  const directory = findRepositoryPath(join('infrastructure', 'configuration', 'workflows', 'comfyui'))!
  let seed = 100
  return {
    conductor, submitted: conductor.submitted, uploads,
    inference: async () => recipeInference(), policies: async () => TEST_POLICIES,
    store: createImageSessionStore(createDiskFileStore(root), () => {}, testWorkspaceConfiguration),
 workspaceId: () => 'w-test',
    loadWorkflow: (name) => loadWorkflow(name, directory),
    seed: () => ++seed,
    ...overrides,
  }
}

test('time-ordered ids sort by creation time', () => {
  const older = uuidv7(1_700_000_000_000)
  const newer = uuidv7(1_700_000_000_001)
  assert(older < newer && /^[0-9a-f-]{36}$/.test(newer) && newer[14] === '7')
})

test('every image is saved beside its metadata.json with the session, request and exact parameters', () => tempDir(async (root) => {
  const deps = fakeDeps(root)
  try {
  const jobs = createScratchJobs(deps)
  const session = await deps.store.create({ name: 'Lighthouses', engine: QWEN_ENGINE })
  const run = await jobs.start({ kind: 'generate', sessionId: session.id, prompt: 'A lighthouse in a storm.', label: 'Lighthouse, storm', tags: ['coast', 'storm'], origin: agent, width: 1344, height: 768 })
  assert((await run.finished).phase === 'complete')

  const imageId = run.job.outputId
  const folder = join(root, 'scratch', 'images', session.id, 'images', imageId)
  const meta = JSON.parse(await readFile(join(folder, 'metadata.json'), 'utf8'))
  assert((await stat(join(folder, 'image.png'))).isFile(), 'the image sits beside its metadata')
  assert(meta.session.name === 'Lighthouses' && meta.label === 'Lighthouse, storm' && meta.tags.join() === 'coast,storm')
  assert(meta.origin.request === 'Show me a lighthouse in a storm' && meta.prompt === 'A lighthouse in a storm.')
  assert(meta.parameters.seed === 101 && meta.parameters.width === 1344 && meta.parameters.height === 768 && meta.parameters.steps === 40)
  assert(meta.image.width === 1 && meta.image.sha256.length === 64 && meta.status === 'complete')
  assert((await deps.store.get(session.id))?.currentImageId === imageId, 'the newest image becomes current')

  const edit = await jobs.start({ kind: 'edit', sessionId: session.id, sourceImageId: imageId, edit: { mode: 'instruction', instruction: 'Make it night.', keepFrame: true }, label: 'Night', tags: [], origin: agent })
  assert((await edit.finished).phase === 'complete')
  const edited = await deps.store.metadata(session.id, edit.job.outputId)
  assert(edited?.sourceImageId === imageId && edited.workflow === 'qwen-image-edit-consistency' && deps.uploads[0] === 'image')

  const replay = await jobs.start({ kind: 'replay', sessionId: session.id, imageId })
  await replay.finished
  const variation = await jobs.start({ kind: 'variation', sessionId: session.id, imageId })
  await variation.finished
  const replayed = await deps.store.metadata(session.id, replay.job.outputId)
  const varied = await deps.store.metadata(session.id, variation.job.outputId)
  assert(replayed?.replayOf === imageId && replayed.parameters.seed === 101, 'a replay keeps the seed')
  assert(varied?.variationOf === imageId && varied.parameters.seed !== 101 && varied.prompt === meta.prompt, 'a variation draws a new seed')
  assert(JSON.stringify(deps.submitted[0]) === JSON.stringify(deps.submitted[2]), 'a replay submits the identical graph')
  } finally { deps.conductor.close() }
}))

test('the gallery pages newest first, filters, and survives a lost index', () => tempDir(async (root) => {
  const deps = fakeDeps(root)
  try {
  const jobs = createScratchJobs(deps)
  const session = await deps.store.create({ name: 'Many', engine: QWEN_ENGINE })
  const ids: string[] = []
  for (let index = 0; index < 5; index++) {
    const run = await jobs.start({ kind: 'generate', sessionId: session.id, prompt: `Picture ${index}.`, label: index % 2 ? 'Odd cat' : 'Even dog', tags: [index % 2 ? 'cat' : 'dog'], origin: agent })
    await run.finished
    ids.push(run.job.outputId)
    await new Promise((done) => setTimeout(done, 2))
  }
  const first = await deps.store.images(session.id, { limit: 2 })
  assert(first.total === 5 && first.images.map((image) => image.id).join() === [ids[4], ids[3]].join() && first.nextCursor === ids[3])
  const second = await deps.store.images(session.id, { limit: 2, cursor: first.nextCursor })
  assert(second.images.map((image) => image.id).join() === [ids[2], ids[1]].join())
  const last = await deps.store.images(session.id, { limit: 2, cursor: second.nextCursor })
  assert(last.images.length === 1 && last.nextCursor === null)
  assert((await deps.store.images(session.id, { query: 'cat' })).total === 2)
  assert((await deps.store.images(null, { query: ids[0].slice(0, 13) })).images[0]?.sessionName === 'Many', 'an id prefix finds an image across sessions')

  // a gallery window reads any page by its offset, and holds a snapshot while new images arrive
  const third = await deps.store.images(session.id, { limit: 2, offset: 2 })
  assert(third.offset === 2 && third.images.map((image) => image.id).join() === [ids[2], ids[1]].join() && third.newer === 0, JSON.stringify(third))
  const held = await deps.store.images(session.id, { limit: 2, offset: 0, asOf: ids[3] })
  assert(held.total === 4 && held.newer === 1 && held.images.map((image) => image.id).join() === [ids[3], ids[2]].join(), 'the snapshot leaves the newer image out and counts it')
  const found = await deps.store.locate(session.id, ids[1])
  assert(found.index === 3 && found.total === 5 && found.previous?.id === ids[2] && found.next?.id === ids[0] && found.image?.id === ids[1], JSON.stringify(found))
  const filtered = await deps.store.locate(session.id, ids[1], { query: 'dog' })
  assert(filtered.index === null && filtered.total === 3, 'an image the filter leaves out is not in its list')
  assert((await deps.store.imageIds(session.id, { query: 'cat' })).join() === [ids[3], ids[1]].join(), 'select-all reads the whole list, newest first')

  await rm(join(root, 'scratch', 'images', session.id, 'index.json'), { force: true })
  assert((await deps.store.images(session.id)).total === 5, 'the catalog is rebuilt from metadata files')

  await deps.store.tagImages(session.id, [ids[0]], ['favourite'], 'add')
  assert((await deps.store.metadata(session.id, ids[0]))?.tags.join() === 'dog,favourite')
  await deps.store.deleteImage(session.id, ids[4])
  assert((await deps.store.images(session.id)).total === 4 && (await deps.store.get(session.id))?.currentImageId === ids[3], 'deleting the current image falls back to the newest')
  } finally { deps.conductor.close() }
}))

test('a session with a fixed seed uses it by default, and a fresh seed when one is asked for', () => tempDir(async (root) => {
  const deps = fakeDeps(root)
  try {
    const jobs = createScratchJobs(deps)
    const session = await deps.store.create({ name: 'Fixed seed', settings: { steps: 20, seed: 777 }, engine: QWEN_ENGINE })
    const seedOf = async (seed: number | null | undefined) => {
      const run = await jobs.start({ kind: 'generate', sessionId: session.id, prompt: 'A lighthouse at dusk.', label: 'Lighthouse', tags: [], origin: agent, ...(seed !== undefined ? { seed } : {}) })
      await run.finished
      return (await deps.store.metadata(session.id, run.job.outputId))?.parameters.seed
    }
    assert(await seedOf(undefined) === 777, 'no seed: the session default')
    const fresh = await seedOf(null)
    assert(typeof fresh === 'number' && fresh !== 777, `a fresh seed is drawn over the session default: ${fresh}`)
  } finally { deps.conductor.close() }
}))

test('deleting while a loop runs: a new image can arrive, and the task lets go of the deleted best image', () => tempDir(async (root) => {
  const deps = fakeDeps(root)
  try {
    const jobs = createScratchJobs(deps)
    const session = await deps.store.create({ name: 'Delete while running', engine: QWEN_ENGINE })
    const ids: string[] = []
    const make = async (index: number) => {
      const run = await jobs.start({ kind: 'generate', sessionId: session.id, prompt: `Keeper ${index}, oil painting.`, label: `Keeper ${index}`, tags: [], origin: agent })
      await run.finished
      ids.push(run.job.outputId)
      await new Promise((done) => setTimeout(done, 2))
    }
    for (let index = 0; index < 3; index++) await make(index)
    const task = { kind: 'loop' as const, count: 8, done: 3, goal: 'keepers', rate: true, learn: true, best: { score: 8, image: ids[1] }, last: { score: 6, image: ids[2] }, stale: 1, setups: [], startedAt: Date.now() }
    await deps.store.setTask(session.id, task)
    // a new image arrives meanwhile, and the user deletes the loop's best image (with an id the session no longer has)
    await make(3)
    const deleted = await deps.store.deleteImages(session.id, [ids[1], uuidv7()])
    assert(deleted.refused.length === 0, JSON.stringify(deleted.refused))
    assert((await deps.store.images(session.id)).images.map((image) => image.id).join() === [ids[3], ids[2], ids[0]].join(), 'the new image stays, the deleted one is gone')
    assert(!(await deps.store.metadata(session.id, ids[1])), 'a deleted image is gone with its files')
    assert(deleted.session.task?.kind === 'loop' && deleted.session.task.best?.image === ids[2] && deleted.session.task.last?.image === ids[2] && deleted.session.task.stale === 0, JSON.stringify(deleted.session.task))
    // a rating step that read the task before the deletion must not bring the deleted best back
    const late = await deps.store.setTask(session.id, { ...task, done: 4, best: { score: 8, image: ids[1] }, last: { score: 7, image: ids[3] } })
    assert(late.task?.kind === 'loop' && late.task.best?.image === ids[3] && late.task.last?.image === ids[3], JSON.stringify(late.task))
    // deleting the last attempt's image leaves a task with no attempt to compare against
    const cleared = await deps.store.deleteImage(session.id, ids[3])
    assert(cleared.task?.kind === 'loop' && cleared.task.best === null && cleared.task.last === null, JSON.stringify(cleared.task))
    // several at once, the current one among them: the current image falls back to the newest one left
    const rest = await deps.store.deleteImages(session.id, [ids[2], ids[0]])
    assert((await deps.store.images(session.id)).total === 0 && rest.session.currentImageId === null, JSON.stringify(rest.session.currentImageId))
  } finally { deps.conductor.close() }
}))

test('a run that fails or is stopped leaves nothing in the gallery', () => tempDir(async (root) => {
  const deps = fakeDeps(root, {}, { hang: true })
  try {
    const jobs = createScratchJobs(deps)
    const session = await deps.store.create({ name: 'Failures', engine: QWEN_ENGINE })
    const run = await jobs.start({ kind: 'generate', sessionId: session.id, prompt: 'x', label: 'x', tags: [], origin: agent })
    await rejects(() => jobs.start({ kind: 'generate', sessionId: session.id, prompt: 'y', label: 'y', tags: [], origin: agent }), 'already making an image')
    assert((await deps.store.catalog(session.id))[0]?.status === 'running', 'the run is recorded before it is submitted')
    // an image still being made is never deleted under its run
    assert((await deps.store.deleteImages(session.id, [run.job.outputId])).refused.join() === run.job.outputId, 'a running image is refused')
    await rejects(() => deps.store.deleteImage(session.id, run.job.outputId), 'Stop the run')
    await new Promise((done) => setTimeout(done, 20))
    assert((await jobs.cancel(session.id))?.phase === 'cancelled' && (await run.finished).phase === 'cancelled')
    assert((await deps.store.catalog(session.id)).length === 0)
  } finally { deps.conductor.close() }

  const deps2 = fakeDeps(root, {}, { error: 'Generation failed in KSampler: out of memory' })
  try {
    const jobs = createScratchJobs(deps2)
    const session = await deps2.store.create({ name: 'Failures2', engine: QWEN_ENGINE })
    const failing = await jobs.start({ kind: 'generate', sessionId: session.id, prompt: 'x', label: 'x', tags: [], origin: agent })
    const failed = await failing.finished
    assert(failed.phase === 'error' && failed.error?.includes('out of memory'), failed.error ?? '')
    assert((await deps2.store.catalog(session.id)).length === 0)
    const files = [...readdirSync(join(root, 'scratch', 'images', session.id, 'images'), { withFileTypes: true })]
    assert(files.length === 0, 'no folder is left behind')
  } finally { deps2.conductor.close() }
}))

test('workspace explorer merges features that share a folder', () => {
  const merged = mergeTrees([
    [{ id: 'folder:assets', label: 'Assets', children: [{ id: 'folder:assets/heroes', label: 'Heroes', children: [{ id: 'hero:1', label: 'Mira' }] }] }],
    [{ id: 'folder:assets', label: 'Assets', children: [{ id: 'folder:assets/props', label: 'Props' }] }, { id: 'folder:scratch', label: 'Scratch' }],
  ])
  assert(merged.length === 2 && merged[0].children?.map((node) => node.id).join() === 'folder:assets/heroes,folder:assets/props')
})

test('an edit takes a pasted picture as its reference and comes out at the size asked for, never at the pasted size', () => tempDir(async (root) => {
  const deps = fakeDeps(root)
  try {
    const jobs = createScratchJobs(deps)
    const session = await deps.store.create({ name: 'Mugs', engine: QWEN_ENGINE })
    // two pictures the user pasted: the scene and the object
    const scene = await deps.store.addPicture(session.id, { png: PNG, label: 'table', picture: defaultStoredPicture('derived') })
    const mug = await deps.store.addPicture(session.id, { png: PNG, label: 'mug', picture: defaultStoredPicture('derived') })
    const edit = (extra: Record<string, unknown>) => jobs.start({
      kind: 'edit', sessionId: session.id, sourceImageId: scene.imageId, edit: { mode: 'instruction', instruction: 'Put the mug from image 2 on the table in image 1.', keepFrame: false },
      label: 'Mug', tags: [], origin: agent, ...extra,
    })
    const run = await edit({ referenceImageId: mug.imageId, output: { size: '16:10' } })
    assert((await run.finished).phase === 'complete')
    const meta = await deps.store.metadata(session.id, run.job.outputId)
    assert(meta?.referenceImageId === mug.imageId && meta.workflow === 'qwen-image-edit', JSON.stringify(meta))
    assert(meta.parameters.width === 1280 && meta.parameters.height === 800 && meta.parameters.extend === true && meta.parameters.fit_width === 800, JSON.stringify(meta.parameters))
    assert(deps.uploads.join() === 'image,reference', deps.uploads.join())
    const graph = deps.submitted.at(-1) as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    assert(graph['17'].class_type === 'ImageScale' && graph['17'].inputs.width === 800 && graph['20'].inputs.width === 1280 && !graph['18'] && !('offset_x' in meta.parameters), JSON.stringify(graph['17']))
    // the reference reaches the encoder at about 1 MP (at its own size beside a 2K source the encoder ran out of memory)
    assert(JSON.stringify(graph['11'].inputs['images.image_1']) === '["17",0]' && JSON.stringify(graph['11'].inputs['images.image_2']) === '["16s",0]', JSON.stringify(graph['11'].inputs))
    assert(graph['16s'].class_type === 'ImageScaleToTotalPixels' && JSON.stringify(graph['16s'].inputs.image) === '["16",0]' && graph['16s'].inputs.megapixels === 1, JSON.stringify(graph['16s']))
    // asked for no size, a tiny pasted picture still comes out at the engine's own size, in its own shape
    const plain = await edit({})
    await plain.finished
    const plainMeta = await deps.store.metadata(session.id, plain.job.outputId)
    assert(plainMeta?.parameters.width === 1024 && plainMeta.parameters.height === 1024 && plainMeta.parameters.extend !== true, JSON.stringify(plainMeta?.parameters))
    // a replay takes the same reference again
    const replay = await jobs.start({ kind: 'replay', sessionId: session.id, imageId: run.job.outputId })
    await replay.finished
    assert((await deps.store.metadata(session.id, replay.job.outputId))?.referenceImageId === mug.imageId && deps.uploads.slice(-2).join() === 'image,reference', deps.uploads.join())
    await rejects(() => edit({ referenceImageId: scene.imageId }), 'pass another image')
    await rejects(() => edit({ referenceImageId: crypto.randomUUID() }), 'not a finished image')
    await rejects(() => jobs.start({ kind: 'edit', sessionId: session.id, sourceImageId: scene.imageId, edit: { mode: 'instruction', instruction: 'Fix the wrist.', keepFrame: true }, output: { size: '16:10' }, label: 'Wrist', tags: [], origin: agent }), 'keep_frame')
  } finally { deps.conductor.close() }
}))

test('an edit is only what the request asks to edit', () => {
  for (const yes of ['edit it', 'Edit the current image: darker', 'edit this one', 'please edit image 2', 'edits to the sky', 'I edited it, now edit again', 'editing the hat']) assert(wantsEdit(yes), yes)
  for (const no of ['make it darker', "don't edit it", 'no edits', 'without editing', 'never edit anything', 'edition of a lighthouse', 'credit']) assert(!wantsEdit(no), no)
})

test('two pictures that differ by a GPU\'s rounding are the same; clearly different or differently sized ones are not', () => {
  const flat = (width: number, height: number, value: number) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(value) })
  assert(samePicture(flat(128, 128, 100), flat(128, 128, 100 + INERT_DIFFERENCE)), 'within the rounding')
  assert(!samePicture(flat(128, 128, 100), flat(128, 128, 100 + INERT_DIFFERENCE + 20)), 'clearly different')
  assert(!samePicture(flat(128, 128, 100), flat(128, 64, 100)), 'different sizes')
})
