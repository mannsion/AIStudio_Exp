import { test } from 'bun:test'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'
import { createScriptsJobs, type ScriptsJobDeps, type ScriptsJobs } from '../../src/plugins/video/scripts/server/jobs.ts'
import type { ScriptsStore } from '../../src/plugins/video/scripts/server/store.ts'
import { newEntity, newScene, newSession, newShot } from '../../src/plugins/video/scripts/domain/defaults.ts'
import type { Actor, ScriptsItem, ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'
import type { ItemSide as Side } from '../../src/plugins/video/scripts/contracts/storage.ts'
import type { ImageJob } from '../../src/lib/image-runs/types.ts'
import type { JournalEntry } from '../../src/lib/journal/types.ts'
import type { PictureJob, PictureResult } from '../../src/server/picture-jobs/types.ts'
import { encodeRgba } from '../../src/server/cutout/raster.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** How long a finished run stays in the live list in these tests. */
const KEEP_MS = 30
const actor: Actor = { by: 'user', area: 'world' }
const PNG = encodeRgba({ width: 4, height: 4, data: new Uint8Array(64).fill(255) })
const JPEG = new Uint8Array([0xff, 0xd8, 0xff, 0xd9])
const CLIP = new Uint8Array([1, 2, 3, 4])

const blank = (id: string, over: Partial<ScriptsItem> = {}): ScriptsItem => ({
  id, kind: 'drawing', state: 'queued', label: id, rev: 1, error: null, media: null,
  for: { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null },
  recipe: null, inputs: [], key: null, createdAt: 1, updatedAt: 1, ...over,
})

/** The store of a session in memory: the parts the jobs use. */
function memory(first: ScriptsSession) {
  const items = new Map<string, ScriptsItem>()
  const files = new Map<string, Uint8Array>()
  const sides = new Map<string, Uint8Array>()
  const journal: JournalEntry[] = []
  const store = {
    capture: () => store,
    session: async () => first,
    items: async () => [...items.values()],
    item: async (_id: string, itemId: string) => items.get(itemId) ?? null,
    createItem: async (_id: string, input: Partial<ScriptsItem> & Pick<ScriptsItem, 'kind' | 'label'>) => {
      const item = blank(input.id ?? crypto.randomUUID(), input)
      items.set(item.id, item)
      return item
    },
    updateItem: async (_id: string, itemId: string, apply: (item: ScriptsItem) => ScriptsItem) => {
      const current = items.get(itemId)
      if (!current) throw new Error('No such item.')
      items.set(itemId, apply(current))
      return items.get(itemId)!
    },
    saveItemMedia: async (_id: string, itemId: string, bytes: Uint8Array, media: Omit<NonNullable<ScriptsItem['media']>, 'bytes'>, options: { newRev?: boolean } = {}) => {
      const current = items.get(itemId)!
      const next: ScriptsItem = { ...current, rev: options.newRev && current.media ? current.rev + 1 : current.rev, state: 'ready', error: null, media: { ...media, bytes: bytes.byteLength } }
      files.set(itemId, bytes)
      items.set(itemId, next)
      return next
    },
    saveItemSide: async (_id: string, itemId: string, rev: number, side: Side, bytes: Uint8Array) => { sides.set(`${itemId}:${rev}:${side}`, bytes) },
    readItemSide: async (_id: string, itemId: string, rev: number, side: Side) => sides.get(`${itemId}:${rev}:${side}`) ?? null,
    readItemMedia: async (_id: string, itemId: string) => files.get(itemId) ?? null,
    appendJournal: async (_id: string, entry: JournalEntry) => { journal.push(entry) },
  }
  return { store: store as unknown as ScriptsStore, items, sides, files, journal }
}

/** A session with a character, a place, one scene and one shot. */
function story(): ScriptsSession {
  let counter = 0
  const id = () => `id${++counter}`
  const june = newEntity({ id: 'june', kind: 'character', name: 'June', now: 1, card: 'A woman in her thirties.' }, id)
  const tom = newEntity({ id: 'tom', kind: 'character', name: 'Tom', now: 1, card: 'A man in his forties.' }, id)
  const diner = newEntity({ id: 'diner', kind: 'place', name: 'Diner', now: 1, card: 'A narrow diner.' }, id)
  const session = newSession({ id: 's1', name: 'Test', now: 1, preset: 'draft', imageEngine: 'qwen-image' })
  return {
    ...session, entities: [june, tom, diner], scenes: [newScene({ id: 'sc1', title: 'Night', now: 1, place: 'diner', present: ['june'] })],
    shots: [newShot({ id: 'sh1', scene: 'sc1', now: 1 })],
  }
}

const result = (kind: PictureResult['kind'], seed: number): PictureResult => ({
  kind, engine: 'qwen-image', workflow: 'qwen-image', params: { seed }, prompt: 'p', seed, models: [{ role: 'model', name: 'm.safetensors' }], loras: [],
})

/** A derived shot as the jobs read it: ready or not, with its key. */
const derivedOf = (over: Record<string, unknown> = {}) => ({
  number: 1, problems: [], references: [], first: null, last: null, voices: [], blocking: { entities: [] }, ready: true, key: 'key-1',
  shot: { id: 'sh1', camera: { framing: 'medium' } }, states: { start: {}, end: {}, problems: [] }, loras: { picture: [], video: [] }, ...over,
})

async function withJobs(over: Partial<ScriptsJobDeps>, run: (context: ReturnType<typeof memory> & { jobs: ScriptsJobs; events: ImageJob[]; picture: PictureJob[]; settled: (id: string) => Promise<void> }) => Promise<void>) {
  const fake = memory(story())
  const events: ImageJob[] = []
  const picture: PictureJob[] = []
  const jobs = createScriptsJobs({
    policies: async () => TEST_POLICIES, catalog: async () => TEST_CATALOG, workspaceId: () => 'w', announce: (_workspace, job) => { events.push(job) },
    now: Date.now, keepMs: KEEP_MS, pictureSlots: 2,
    pictures: {
      run: async (job, hooks) => {
        picture.push(job)
        const outcome = result(job.op === 'generate' ? 'generate' : 'edit', 7)
        await hooks.save(PNG, outcome)
        return outcome
      },
    },
    derive: () => derivedOf() as never,
    specOf: () => ({
      task: 'frames', frames: 124, width: 1344, height: 768, first: 'prev#end', last: null, pins: [], audioPins: [], pictures: [], videos: [], audios: [],
      continueFrom: null, control: null, layout: null, blocking: null, words: {},
    }) as never,
    plan: (input) => ({
      preset: { id: input.preset }, sampling: { model: 'h3.safetensors', loras: [], files: { textEncoder: null, vae: null, audioVae: null } }, spec: input.spec,
      compiled: { workflow: 'minimax-h3-fl2va', params: { length: 124, model: 'h3.safetensors' }, files: { first: 'prev#end' }, stages: [], prompt: 'June sits.', problems: [] },
    }) as never,
    runShot: async () => ({ bytes: CLIP, seconds: 5.17, frames: 124, loader: 'h3.safetensors' }),
    media: {
      run: async () => ({ outputs: [{ name: 'out' }] }) as never,
      download: async (_job: string, name: string) => new Response(name.includes('poster') ? JPEG : PNG).body!,
      cleanup: async () => {},
    },
    ...over,
  }, new Map(), new Map(), new Map())
  const settled = async (id: string) => {
    await sleep(1)
    while (jobs.running(id)) await sleep(5)
  }
  try {
    await run({ jobs, ...fake, events, picture, settled })
  } finally {
    // the finished jobs' timers
    await sleep(KEEP_MS + 40)
  }
}

test('a drawing is generated on the session\'s engine in the kind\'s shape at the model\'s own size, saved as a picture with its recipe and a line in the journal', () => withJobs({}, async ({ jobs, store, items, journal, picture, events, settled }) => {
  await store.createItem('s1', { id: 'd1', kind: 'drawing', label: 'June, front', for: { ...blank('x').for, entity: 'june', view: 'front' } })
  await jobs.draw(store, 's1', [{ item: 'd1', mode: 'generate', prompt: 'June, front view', source: null, references: [], seed: 7 }], actor)
  assert(jobs.running('d1'), 'the work is registered when the call returns')
  await settled('d1')
  const job = picture[0]
  assert(job?.op === 'generate' && job.engine === 'qwen-image' && job.aspect === '2:3' && job.width === undefined && job.prompt === 'June, front view', JSON.stringify(job))
  const done = items.get('d1')!
  assert(done.state === 'ready' && done.media?.type === 'image' && done.media.ext === 'png' && done.media.width === 4, JSON.stringify(done.media))
  const recipe = done.recipe as Record<string, unknown>
  assert(recipe.engine === 'qwen-image' && recipe.workflow === 'qwen-image' && recipe.prompt === 'p' && recipe.seed === 7, JSON.stringify(recipe))
  assert(journal.some((entry) => entry.action === 'item.ready' && entry.target === 'd1' && entry.by === 'user' && entry.area === 'world'), JSON.stringify(journal))
  assert(events.some((event) => event.ownerId === 'd1' && event.outputId === 'd1' && event.phase === 'complete'))
  assert(!jobs.list().some((listed) => listed.running))
}))

test('a drawing edit changes the source picture on the edit engine (Qwen-Image 2.1 when the script names none) with the references, and records its inputs', () => withJobs({}, async ({ jobs, store, items, picture, settled }) => {
  await store.createItem('s1', { id: 'front', kind: 'drawing', label: 'June, front' })
  await store.saveItemMedia('s1', 'front', PNG, { type: 'image', ext: 'png', contentType: 'image/png', width: 4, height: 4 })
  await store.createItem('s1', { id: 'd2', kind: 'drawing', label: 'June, side' })
  await jobs.draw(store, 's1', [{ item: 'd2', mode: 'edit', prompt: 'the same person, seen from the side', source: 'front', references: ['front'], seed: 3 }], actor)
  await settled('d2')
  const job = picture[0]
  assert(job?.op === 'edit' && job.engine === 'qwen-image' && job.image.bytes.length === PNG.length && job.references?.length === 1 && job.instruction.includes('side'), JSON.stringify(job))
  const done = items.get('d2')!
  assert(done.state === 'ready' && done.inputs.length === 2 && done.inputs[0]!.item === 'front' && done.inputs[0]!.as === 'source' && done.inputs[1]!.as === 'reference 1', JSON.stringify(done.inputs))
}))

test('a frame with no base is drawn from its instruction in the canvas shape; one with a base is an edit of it, reframed when its shape differs', () => withJobs({}, async ({ jobs, store, items, picture, settled }) => {
  await store.createItem('s1', { id: 'plate', kind: 'drawing', label: 'Diner' })
  await store.saveItemMedia('s1', 'plate', PNG, { type: 'image', ext: 'png', contentType: 'image/png', width: 4, height: 4 })
  await store.createItem('s1', { id: 'f1', kind: 'frame', label: 'First' })
  await store.createItem('s1', { id: 'f2', kind: 'frame', label: 'Last' })
  await jobs.frame(store, 's1', [
    { item: 'f1', shot: 'sh1', role: 'first', instruction: 'June in the booth', base: null, references: [], seed: 1 },
    { item: 'f2', shot: 'sh1', role: 'last', instruction: 'June stands', base: 'plate', references: [], seed: 2 },
  ], actor)
  await settled('f1')
  await settled('f2')
  const generated = picture.find((job) => job.op === 'generate')
  const edited = picture.find((job) => job.op === 'edit')
  // a new script is on the Fast canvas (1216×704)
  assert(generated?.op === 'generate' && generated.shape?.width === 1216 && generated.shape.height === 704 && generated.width === undefined && generated.prompt === 'June in the booth', JSON.stringify(generated && { shape: generated.shape, prompt: generated.prompt }))
  assert(edited?.op === 'edit' && edited.size === '1216:704' && edited.fit === 'reframe', JSON.stringify(edited && { size: edited.size, fit: edited.fit }))
  assert(items.get('f1')!.state === 'ready' && items.get('f2')!.state === 'ready')
}))

test('an edit whose source is a take\'s last frame reads the end side and records the take as the source', () => withJobs({}, async ({ jobs, store, items, picture, sides, settled }) => {
  await store.createItem('s1', { id: 'take1', kind: 'take', label: 'Take' })
  await store.saveItemMedia('s1', 'take1', CLIP, { type: 'video', ext: 'mp4', contentType: 'video/mp4', width: 4, height: 4 })
  sides.set('take1:1:end.png', PNG)
  await store.createItem('s1', { id: 'f9', kind: 'frame', label: 'First' })
  await jobs.frame(store, 's1', [{ item: 'f9', shot: 'sh1', role: 'last', instruction: 'June stands', base: 'take1#end', references: [], seed: 2 }], actor)
  await settled('f9')
  const job = picture[0]
  assert(job?.op === 'edit' && job.image.name === 'take1.png' && job.image.bytes.length === PNG.length, JSON.stringify(job && { op: job.op }))
  const done = items.get('f9')!
  assert(done.state === 'ready' && done.inputs.length === 1 && done.inputs[0]!.item === 'take1' && done.inputs[0]!.rev === 1 && done.inputs[0]!.as === 'source', JSON.stringify(done.inputs))
}))

test('a picture that fails keeps its item with the engine\'s own words; a stopped one is cancelled', async () => {
  let calls = 0
  await withJobs({
    pictures: {
      run: async (_job, hooks) => {
        if (calls++ === 0) throw new Error('The image engine ran out of memory.')
        await new Promise((_resolve, reject) => hooks.signal.addEventListener('abort', () => reject(hooks.signal.reason)))
        throw new Error('unreachable')
      },
    },
  }, async ({ jobs, store, items, journal, events, settled }) => {
    for (const id of ['a', 'b']) await store.createItem('s1', { id, kind: 'drawing', label: id })
    const work = (item: string) => ({ item, mode: 'generate' as const, prompt: 'x', source: null, references: [], seed: 1 })
    await jobs.draw(store, 's1', [work('a')], actor)
    await settled('a')
    const failed = items.get('a')!
    assert(failed.state === 'failed' && failed.error?.includes('ran out of memory') && failed.media === null, JSON.stringify(failed))
    assert(journal.some((entry) => entry.action === 'item.failed' && entry.result?.includes('ran out of memory')))
    assert(events.some((job) => job.ownerId === 'a' && job.phase === 'error'))

    await jobs.draw(store, 's1', [work('b')], actor)
    await sleep(20)
    await jobs.cancel('b')
    assert(items.get('b')!.state === 'cancelled' && !jobs.running('b'))
  })
})

test('a render refuses a shot that is not ready, saying why, and reads nothing', async () => {
  let ran = false
  await withJobs({
    derive: () => derivedOf({
      ready: false, problems: [{ level: 'error', message: 'June holds two cups with one hand' }, { level: 'warning', message: 'a warning' }],
      first: { problem: 'The first frame is not approved' },
    }) as never,
    runShot: async () => { ran = true; return { bytes: CLIP, seconds: 5, frames: 120, loader: '' } },
  }, async ({ jobs, store, items, settled }) => {
    await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 5 }], actor)
    await settled('t1')
    const failed = items.get('t1')!
    assert(failed.state === 'failed' && failed.media === null, JSON.stringify(failed))
    assert(failed.error?.includes('June holds two cups with one hand') && failed.error.includes('The first frame is not approved') && !failed.error.includes('a warning'), String(failed.error))
    assert(!ran, 'nothing was rendered')
  })
})

test('a render saves the take with its key, recipe and inputs, and cuts its poster and last frame', () => {
  const calls: { files: Record<string, string>; media: string[]; seed: unknown }[] = []
  return withJobs({
    runShot: async (compiled, media, hooks) => {
      calls.push({ files: compiled.files, media: Object.keys(media), seed: null })
      hooks.timer?.stage('Sampling video and audio')
      await sleep(3)
      hooks.timer?.end()
      return { bytes: CLIP, seconds: 5.17, frames: 124, loader: 'h3.safetensors' }
    },
  }, async ({ jobs, store, items, sides, journal, settled }) => {
    // the take before: its last frame is this shot's first
    await store.createItem('s1', { id: 'prev', kind: 'take', label: 'Take before' })
    await store.saveItemMedia('s1', 'prev', CLIP, { type: 'video', ext: 'mp4', contentType: 'video/mp4', width: 1344, height: 768, frames: 124, fps: 24, seconds: 5.17, hasAudio: true })
    await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
    await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 11 }], actor)
    await settled('t1')
    assert(calls.length === 1 && calls[0]!.files.first === 'prev#end#first' && calls[0]!.media.includes('prev#end#first'), JSON.stringify(calls))
    const done = items.get('t1')!
    assert(done.state === 'ready' && done.key === 'key-1', JSON.stringify(done))
    assert(done.media?.type === 'video' && done.media.ext === 'mp4' && done.media.frames === 124 && done.media.seconds === 5.17 && done.media.hasAudio === true && done.media.width === 1344, JSON.stringify(done.media))
    const recipe = done.recipe as Record<string, unknown>
    const timings = recipe.timings as { stage: string }[]
    assert(recipe.preset === 'draft' && recipe.seed === 11 && recipe.prompt === 'June sits.' && timings.some((entry) => entry.stage === 'Sampling video and audio'), JSON.stringify(recipe))
    assert(done.inputs.length === 1 && done.inputs[0]!.item === 'prev' && done.inputs[0]!.as === 'first', JSON.stringify(done.inputs))
    assert(sides.get('t1:1:poster.jpg')?.length === JPEG.length && sides.get('t1:1:end.png')?.length === PNG.length && sides.get('t1:1:middle.png')?.length === PNG.length, JSON.stringify([...sides.keys()]))
    assert(journal.some((entry) => entry.action === 'item.ready' && entry.target === 't1'))
  })
})

test('takes of a workspace render one at a time, in the order they were queued', () => {
  let active = 0
  let most = 0
  const order: string[] = []
  return withJobs({
    runShot: async (_compiled, _media, hooks) => {
      active++
      most = Math.max(most, active)
      order.push(hooks.jobId.split(':')[2]!)
      await sleep(15)
      active--
      return { bytes: CLIP, seconds: 5, frames: 124, loader: '' }
    },
  }, async ({ jobs, store, settled }) => {
    await store.createItem('s1', { id: 'prev', kind: 'take', label: 'Take before' })
    await store.saveItemMedia('s1', 'prev', CLIP, { type: 'video', ext: 'mp4', contentType: 'video/mp4', width: 1344, height: 768, frames: 124, fps: 24, seconds: 5, hasAudio: true })
    await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
    for (const id of ['t1', 't2', 't3']) await store.createItem('s1', { id, kind: 'take', label: id })
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }, { item: 't2', shot: 'sh1', seed: 2 }, { item: 't3', shot: 'sh1', seed: 3 }], actor)
    for (const id of ['t1', 't2', 't3']) await settled(id)
    assert(most === 1 && order.join() === 't1,t2,t3', `${most} ${order.join()}`)
  })
})

test('stopping a queued take cancels it and lets the next one go', () => withJobs({
  runShot: async (_compiled, _media, hooks) => {
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(resolve, 20)
      hooks.signal.addEventListener('abort', () => { clearTimeout(timer); reject(hooks.signal.reason) })
    })
    return { bytes: CLIP, seconds: 5, frames: 124, loader: '' }
  },
}, async ({ jobs, store, items, settled }) => {
  await store.createItem('s1', { id: 'prev', kind: 'take', label: 'Take before' })
  await store.saveItemMedia('s1', 'prev', CLIP, { type: 'video', ext: 'mp4', contentType: 'video/mp4', width: 1344, height: 768, frames: 124, fps: 24, seconds: 5, hasAudio: true })
  await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
  for (const id of ['t1', 't2']) await store.createItem('s1', { id, kind: 'take', label: id })
  await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }, { item: 't2', shot: 'sh1', seed: 2 }], actor)
  await sleep(5)
  await jobs.cancelSession('s1')
  assert(items.get('t1')!.state === 'cancelled' && items.get('t2')!.state === 'cancelled')
  await settled('t1')
  assert(!jobs.running('t2'))
}))

/** A continued shot's spec, and a planner that names the files a continuation sends the way the shared planner does. */
const continuedSpec = () => ({
  task: 'references', frames: 124, width: 1344, height: 768, first: null, last: null, pins: [], audioPins: [], pictures: [], videos: [], audios: [],
  continueFrom: { key: 'prev', frames: 8, sound: true }, control: null, layout: null, blocking: null, words: {},
}) as never

function continuedDeps(seen: { saveLatent: unknown[]; loras: unknown[][]; calls: { files: Record<string, string>; media: string[] }[] }, over: Partial<ScriptsJobDeps> = {}): Partial<ScriptsJobDeps> {
  return {
    derive: () => derivedOf({ continuation: { take: 'prev', rev: 1, frames: 8 } }) as never,
    specOf: continuedSpec,
    plan: (input) => {
      seen.saveLatent.push(input.saveLatent)
      seen.loras.push([...input.loras ?? []])
      const latent = input.spec.continueFrom?.latent
      return {
        preset: { id: input.preset }, sampling: { model: 'h3.safetensors', loras: input.loras ?? [], files: { textEncoder: null, vae: null, audioVae: null } }, spec: input.spec,
        compiled: { workflow: 'minimax-h3-ref2va', params: { length: 124 }, files: { continue_clip: 'prev', ...latent ? { continue_latent: latent } : {} }, stages: [], prompt: 'June sits.', problems: [] },
      } as never
    },
    runShot: async (compiled, media) => {
      seen.calls.push({ files: compiled.files, media: Object.keys(media) })
      return { bytes: CLIP, seconds: 5.17, frames: 124, loader: 'h3.safetensors', latent: new Uint8Array([9, 9]) }
    },
    // the media service probes the clip to continue and cuts its tail; the poster and end frame come from the same fake
    media: {
      run: async (spec: { op: string }) => (spec.op === 'probe'
        ? { probe: { durationMs: 5170, video: { frames: 124, fps: 24, width: 960, height: 768 } }, outputs: [] }
        : { outputs: [{ name: 'out' }] }) as never,
      download: async (_job: string, name: string) => new Response(name.includes('poster') ? JPEG : name.endsWith('.mp4') ? CLIP : PNG).body!,
      cleanup: async () => {},
    },
    ...over,
  }
}

const prevTake = async (store: ScriptsStore, width = 1344) => {
  await store.createItem('s1', { id: 'prev', kind: 'take', label: 'Take before' })
  await store.saveItemMedia('s1', 'prev', CLIP, { type: 'video', ext: 'mp4', contentType: 'video/mp4', width, height: 768, frames: 124, fps: 24, seconds: 5.17, hasAudio: true })
}

test('a continued take sends the take before\'s latent when it has one at this size, records what it continued and adds the anti-burn LoRA once', () => {
  const seen = { saveLatent: [] as unknown[], loras: [] as unknown[][], calls: [] as { files: Record<string, string>; media: string[] }[] }
  return withJobs(continuedDeps(seen), async ({ jobs, store, items, sides, settled }) => {
    await prevTake(store)
    await store.saveItemSide('s1', 'prev', 1, 'latent.safetensors', new Uint8Array([5, 6, 7]))
    await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 3 }], actor)
    await settled('t1')
    const call = seen.calls[0]!
    assert(call.files.continue_latent === 'prev#latent' && !('continue_clip' in call.files) && call.media.includes('prev#latent'), JSON.stringify(call))
    const done = items.get('t1')!
    const recipe = done.recipe as { continued?: { take: string; rev: number; frames: number }; loras: { name: string }[] }
    assert(recipe.continued?.take === 'prev' && recipe.continued.rev === 1 && recipe.continued.frames === 8, JSON.stringify(recipe))
    assert(recipe.loras.filter((lora) => lora.name.includes('antiburn')).length === 1, JSON.stringify(recipe.loras))
    assert(done.inputs.some((input) => input.item === 'prev' && input.as === 'continue'), JSON.stringify(done.inputs))
    assert(sides.get('t1:1:latent.safetensors')?.length === 2, 'the run\'s latent is kept as a side of the take')
  })
})

test('a continued take sends the clip when the take before has no latent at this size', () => {
  const seen = { saveLatent: [] as unknown[], loras: [] as unknown[][], calls: [] as { files: Record<string, string>; media: string[] }[] }
  return withJobs(continuedDeps(seen), async ({ jobs, store, settled, items }) => {
    await prevTake(store, 960)
    await store.saveItemSide('s1', 'prev', 1, 'latent.safetensors', new Uint8Array([5]))
    await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 3 }], actor)
    await settled('t1')
    const call = seen.calls[0]
    assert(call && !('continue_latent' in call.files) && call.files.continue_clip === 'prev#continue' && call.media.includes('prev#continue'), JSON.stringify([call, items.get('t1')?.error]))
  })
})

test('a take asks to save its latent when the next shot of its scene continues it', () => {
  const seen = { saveLatent: [] as unknown[], loras: [] as unknown[][], calls: [] as { files: Record<string, string>; media: string[] }[] }
  return withJobs(continuedDeps(seen, { specOf: () => ({ ...(continuedSpec() as object), continueFrom: null, first: 'prev#end' }) as never }), async ({ jobs, store, settled }) => {
    await prevTake(store)
    await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
    await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
    // a second shot that says it continues the first
    const first = await store.session('s1')
    const second = { ...first!.shots[0]!, id: 'sh2', continues: true }
    ;(first as { shots: unknown[] }).shots = [first!.shots[0]!, second]
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 3 }], actor)
    await settled('t1')
    assert(seen.saveLatent[0] === true, JSON.stringify(seen.saveLatent))
  })
})

test('an edit drawing runs on the engine, model and text encoder it was given', () => withJobs({}, async ({ jobs, store, picture, settled }) => {
  await store.createItem('s1', { id: 'front', kind: 'drawing', label: 'June, front' })
  await store.saveItemMedia('s1', 'front', PNG, { type: 'image', ext: 'png', contentType: 'image/png', width: 4, height: 4 })
  await store.createItem('s1', { id: 'd2', kind: 'drawing', label: 'June, side' })
  await jobs.draw(store, 's1', [{ item: 'd2', mode: 'edit', prompt: 'from the side', source: 'front', references: [], seed: 3, engine: 'qwen-image', model: 'qwen-adult.safetensors', textEncoder: 'enc.safetensors' }], actor)
  await settled('d2')
  const job = picture[0]
  assert(job?.op === 'edit' && job.engine === 'qwen-image' && job.model === 'qwen-adult.safetensors' && job.textEncoder === 'enc.safetensors', JSON.stringify(job && { engine: job.engine, model: job.model, textEncoder: job.textEncoder }))
}))

/** A track of frames with these people counts (vision ready). */
const tracked = (counts: number[]) => async () => counts.map((count, at) => ({
  frame: at * 48, at: at * 2, luminance: 0.5,
  vision: { version: 1, state: 'ready', at: 1, engine: 'take-check', result: { people: Array.from({ length: count }, () => ({})), summary: { people: count, objects: {} } } },
})) as never

/** A shot with two characters present at its start. */
const twoPresent = () => derivedOf({ states: { start: { june: { entity: 'june', present: true }, tom: { entity: 'tom', present: true } }, end: {}, problems: [] } }) as never

/** Turns the script's checks on: its takes are counted by vision and cut onto a contact sheet. */
async function checksOn(store: ScriptsStore) {
  const session = await store.session('s1')
  ;(session as { settings: ScriptsSession['settings'] }).settings = { ...session!.settings, checks: true }
}

test('checks off: a take gets its poster, middle and last frame, but no contact sheet and no vision count', () => {
  let counted = 0
  return withJobs({
    derive: twoPresent, track: async () => { counted++; return [] as never },
  }, async ({ jobs, store, items, sides, settled }) => {
    await prevTake(store)
    await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
    await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
    await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }], actor)
    await settled('t1')
    const done = items.get('t1')!
    const saved = [...sides.keys()].filter((key) => key.startsWith('t1:'))
    assert(done.state === 'ready' && !done.check && counted === 0, JSON.stringify(done))
    assert(saved.some((key) => key.endsWith('end.png')) && !saved.some((key) => key.endsWith('sheet.png')), JSON.stringify(saved))
  })
})

test('a take with more people than the shot shows gets a failed rules check naming them', () => withJobs({
  derive: twoPresent, track: tracked([2, 2, 2, 3]),
}, async ({ jobs, store, items, settled }) => {
  await checksOn(store)
  await prevTake(store)
  await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
  await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
  await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }], actor)
  await settled('t1')
  const done = items.get('t1')!
  assert(done.state === 'ready' && done.check?.by === 'rules' && done.check.ok === false, JSON.stringify(done.check))
  assert(done.check.problems.some((problem) => problem.includes('3')), JSON.stringify(done.check))
}))

test('a take with the people the shot shows passes the rules check', () => withJobs({
  derive: twoPresent, track: tracked([2, 2, 2, 2]),
}, async ({ jobs, store, items, settled }) => {
  await checksOn(store)
  await prevTake(store)
  await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
  await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
  await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }], actor)
  await settled('t1')
  assert(items.get('t1')!.check?.ok === true, JSON.stringify(items.get('t1')!.check))
}))

test('a rules check that throws leaves the take ready and unchecked', () => withJobs({
  derive: twoPresent, track: async () => { throw new Error('vision is off') },
}, async ({ jobs, store, items, settled }) => {
  await checksOn(store)
  await prevTake(store)
  await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
  await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
  await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }], actor)
  await settled('t1')
  const done = items.get('t1')!
  assert(done.state === 'ready' && !done.check, JSON.stringify(done))
}))

/** A frame on the plate, counted against two people with these counts in turn. */
async function countedFrame(counts: number[]) {
  let at = 0
  const counted: number[] = []
  const deps: Partial<ScriptsJobDeps> = { countPeople: async () => { const n = counts[Math.min(at++, counts.length - 1)]!; counted.push(n); return n } }
  let outcome: { edits: number; check: ScriptsItem['check']; counted: number[] } | null = null
  await withJobs(deps, async ({ jobs, store, items, picture, events, settled }) => {
    await store.createItem('s1', { id: 'plate', kind: 'drawing', label: 'Plate' })
    await store.saveItemMedia('s1', 'plate', PNG, { type: 'image', ext: 'png', contentType: 'image/png', width: 4, height: 4 })
    await store.createItem('s1', { id: 'f1', kind: 'frame', label: 'First' })
    await jobs.frame(store, 's1', [{ item: 'f1', shot: 'sh1', role: 'first', instruction: 'two people', base: 'plate', references: [], seed: 5, expected: { min: 2, max: 2, partial: false } }], actor)
    await settled('f1')
    assert(items.get('f1')!.state === 'ready', JSON.stringify(items.get('f1')))
    assert(events.some((event) => event.ownerId === 'f1' && event.stage === 'Counting the people'), 'the count is its own stage')
    outcome = { edits: picture.filter((job) => job.op === 'edit').length, check: items.get('f1')!.check, counted }
  })
  return outcome!
}

test('a composed frame with more people than it shows is drawn once more with a new seed and counted again; never a third time', async () => {
  const over = await countedFrame([3, 2])
  assert(over.edits === 2 && over.check?.ok === true && over.check.signals?.people.join() === '3,2', JSON.stringify(over))
  const twice = await countedFrame([3, 3, 3])
  assert(twice.edits === 2 && twice.check?.ok === false && /2 people expected, 3 people found/.test(twice.check.problems[0] ?? ''), JSON.stringify(twice))
  const equal = await countedFrame([2])
  assert(equal.edits === 1 && equal.check?.ok === true && !equal.check.problems.length, JSON.stringify(equal))
  const under = await countedFrame([1])
  assert(under.edits === 1 && under.check?.ok === true && /only noted/.test(under.check.problems[0] ?? ''), 'fewer is only noted: ' + JSON.stringify(under))
})

test('a take\'s last frame is counted against the people the shot ends with, checks or not', () => withJobs({
  derive: twoPresent, countPeople: async () => 3,
}, async ({ jobs, store, items, settled }) => {
  await prevTake(store)
  await store.saveItemSide('s1', 'prev', 1, 'end.png', PNG)
  await store.createItem('s1', { id: 't1', kind: 'take', label: 'Take' })
  await jobs.render(store, 's1', [{ item: 't1', shot: 'sh1', seed: 1 }], actor)
  await settled('t1')
  const check = items.get('t1')!.check
  assert(check?.by === 'rules' && check.ok === false && check.signals?.frames === 1 && /3 people found/.test(check.problems[0] ?? ''), JSON.stringify(check))
}))

test('a reference drawing is counted exactly: a person in an empty place is redrawn once, then it stands flagged', async () => {
  let calls = 0
  await withJobs({ countPeople: async () => { calls++; return 1 } }, async ({ jobs, store, items, picture, settled }) => {
    await store.createItem('s1', { id: 'plate', kind: 'drawing', label: 'Plate' })
    await jobs.draw(store, 's1', [{ item: 'plate', mode: 'generate', prompt: 'an empty room', source: null, references: [], seed: 3, expected: { min: 0, max: 0, partial: false } }], actor)
    await settled('plate')
    const check = items.get('plate')!.check
    assert(picture.length === 2 && calls === 2 && check?.ok === false && check.signals?.people.join() === '1,1' && /nobody expected, 1 person found/.test(check.problems[0] ?? ''), JSON.stringify({ n: picture.length, check }))
  })
  await withJobs({ countPeople: async () => 0 }, async ({ jobs, store, items, picture, settled }) => {
    await store.createItem('s1', { id: 'front', kind: 'drawing', label: 'June, front' })
    await jobs.draw(store, 's1', [{ item: 'front', mode: 'generate', prompt: 'June', source: null, references: [], seed: 3, expected: { min: 1, max: 1, partial: false } }], actor)
    await settled('front')
    assert(picture.length === 2 && items.get('front')!.check?.ok === false, 'a portrait with nobody in it is redone once, then flagged')
  })
})
