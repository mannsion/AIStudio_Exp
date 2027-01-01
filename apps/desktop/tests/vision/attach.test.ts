import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import type { VisionPipeline, VisionResult, VisionStatus } from '../../../../infrastructure/vision/contracts/api.ts'
import { createVision, VISION_OFF, VISION_STALE, type VisionDeps } from '../../src/server/vision/attach.ts'
import type { VisionClient } from '../../src/server/vision/client.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import type { PictureMetadata, StoredPicture } from '../../src/lib/pictures/types.ts'
import { visionPathOf, type VisionRecord, type VisionState } from '../../src/lib/vision/types.ts'

/** attachVision writes pending then the outcome into the picture's metadata, announces each, and never throws. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const PNG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3])
const PIPELINE: VisionPipeline = { id: 'fake', label: 'Fake', analyzers: [] }
const RESULT: VisionResult = {
  version: 1, image: { width: 8, height: 8 }, pipeline: 'fake', device: 'cpu', timings: { totalMs: 1, byAnalyzer: {} },
  objects: [], people: [], summary: { people: 0, objects: {} },
}
const status = (state: VisionStatus['state'], extra: Partial<VisionStatus> = {}): VisionStatus => ({
  ok: true, version: 1, state, pipeline: { id: 'fake', label: 'Fake', hash: 'h1' }, detail: null, progress: null,
  device: { kind: 'cpu', name: 'CPU', providers: [] }, cpu: {} as VisionStatus['cpu'], models: [], queue: 0, error: null, ...extra,
})

const POLICY = { analyzeTimeoutMs: 1000, readyWaitMs: 80, pendingStaleMs: 1000, bootPollMs: 10, concurrency: 1 }

async function fixture(overrides: Partial<VisionDeps> = {}, client: Partial<VisionClient> = {}) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-vision-'))
  const store = createDiskFileStore(root)
  // the pictures of a fake plugin: every picture file is one, and its stored block lives in memory
  const stored = new Map<string, StoredPicture>()
  const updates: { path: string; workspaceId: string | null }[] = []
  const announced: { workspaceId: string; path: string; state: VisionState }[] = []
  const calls = { analyze: 0, put: 0 }
  const deps: VisionDeps = {
    client: {
      status: async () => status('ready'),
      putPipeline: async () => { calls.put++; return status('preparing') },
      analyze: async () => { calls.analyze++; return RESULT },
      ...client,
    },
    policy: async () => POLICY,
    enabled: async () => true,
    engine: async () => ({ id: 'fake-engine', pipeline: PIPELINE }),
    workspaceId: () => 'w1',
    announce: (workspaceId, event) => { announced.push({ workspaceId, ...event }) },
    locate: (path) => /\.(png|jpe?g|webp)$/.test(path) ? { source: 'fake', ref: path } : null,
    metadata: async (_store, ref) => ({ ref, ...stored.get(ref.ref) ?? { origin: { by: 'generated' }, lineage: [] } }) as PictureMetadata,
    update: async (_store, ref, patch, workspaceId) => {
      updates.push({ path: ref.ref, workspaceId })
      stored.set(ref.ref, { ...stored.get(ref.ref) ?? { origin: { by: 'generated' }, lineage: [] }, ...patch })
      return true
    },
    now: Date.now,
    ...overrides,
  }
  const read = async (path: string) => stored.get(path)?.vision ?? null
  return { store, announced, calls, stored, updates, vision: createVision(deps), read, cleanup: () => rm(root, { recursive: true, force: true }) }
}

test('attachVision writes pending, then the result, and announces both', async () => {
  let during: VisionRecord | null = null
  const f: Awaited<ReturnType<typeof fixture>> = await fixture({}, {
    analyze: async (bytes, type) => { assert(bytes.length === PNG.length && type === 'image/png'); during = await f.read('images/a/image.png'); return RESULT },
  })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'images/a/image.png', bytes: PNG }])
    assert((during as VisionRecord | null)?.state === 'pending', 'pending while the service works')
    const record = await f.read('images/a/image.png')
    assert(record?.state === 'ready' && record.engine === 'fake-engine' && record.result.image.width === 8, 'the result is kept')
    assert(JSON.stringify(f.announced.map((event) => event.state)) === '["pending","ready"]' && f.announced[0].workspaceId === 'w1' && f.announced[0].path === 'images/a/image.png')
  } finally { await f.cleanup() }
})

test('attachVision reads the picture from the store when no bytes are given, and skips what is not a picture', async () => {
  const f = await fixture()
  try {
    await f.store.write('images/b/image.png', PNG, 'image/png', 1e6)
    await f.store.write('images/b/notes.txt', new Uint8Array([1]), 'text/plain', 1e6)
    await f.vision.attachVision([{ store: f.store, path: 'images/b/image.png' }, { store: f.store, path: 'images/b/notes.txt' }])
    assert((await f.read('images/b/image.png'))?.state === 'ready')
    assert(await f.read('images/b/notes.txt') === null && f.calls.analyze === 1, 'only the picture is analysed')
  } finally { await f.cleanup() }
})

test('attachVision keeps an unavailable record when vision is off, and never calls the service', async () => {
  const f = await fixture({ enabled: async () => false })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'a.png', bytes: PNG }])
    const record = await f.read('a.png')
    assert(record?.state === 'unavailable' && record.reason === VISION_OFF && f.calls.analyze === 0)
  } finally { await f.cleanup() }
})

test('attachVision keeps the service sentence as a failed record', async () => {
  const f = await fixture({}, { analyze: async () => { throw new Error('That picture cannot be decoded.') } })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'a.jpg', bytes: PNG }])
    const record = await f.read('a.jpg')
    assert(record?.state === 'failed' && record.error === 'That picture cannot be decoded.' && record.engine === 'fake-engine', JSON.stringify(record))
  } finally { await f.cleanup() }
})

test('attachVision keeps unavailable when the service is not ready in time, and gives an idle service its pipeline', async () => {
  const f = await fixture({}, { status: async () => status('idle', { pipeline: null }) })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'a.webp', bytes: PNG }])
    const record = await f.read('a.webp')
    assert(record?.state === 'unavailable' && /not ready/.test(record.reason), JSON.stringify(record))
    assert(f.calls.put > 0 && f.calls.analyze === 0, 'an idle service is given the pipeline')
  } finally { await f.cleanup() }
})

test('attachVision waits for a service that becomes ready within the wait', async () => {
  let polls = 0
  const f = await fixture({}, { status: async () => status(++polls < 3 ? 'preparing' : 'ready') })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'a.png', bytes: PNG }])
    assert((await f.read('a.png'))?.state === 'ready' && polls === 3)
  } finally { await f.cleanup() }
})

test('attachVision announces nothing without a workspace, and never throws when the store fails', async () => {
  const f = await fixture({ workspaceId: () => null })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'a.png', bytes: PNG }])
    assert(f.announced.length === 0 && (await f.read('a.png'))?.state === 'ready')
    const broken = await fixture({ update: async () => { throw new Error('disk full') } })
    try { await broken.vision.attachVision([{ store: broken.store, path: 'b.png', bytes: PNG }, { store: f.store, path: '../escape.png', bytes: PNG }]) } finally { await broken.cleanup() }
  } finally { await f.cleanup() }
})

test('attachVision skips a path no plugin owns, and never writes a sidecar', async () => {
  const f = await fixture({ locate: () => null })
  try {
    await f.vision.attachVision([{ store: f.store, path: 'free/a.png', bytes: PNG }, { store: f.store, path: 'free/b.png', bytes: PNG }])
    assert(f.calls.analyze === 0 && f.updates.length === 0 && f.announced.length === 0, 'nothing is analysed or written')
    assert((await f.store.list('')).length === 0, 'no sidecar file')
  } finally { await f.cleanup() }
})

test('attachVision passes the workspace to the picture update and keeps the picture\'s other metadata', async () => {
  const f = await fixture()
  try {
    f.stored.set('a.png', { origin: { by: 'edited' }, lineage: [] })
    await f.vision.attachVision([{ store: f.store, path: 'a.png', bytes: PNG }])
    assert(f.updates.length === 2 && f.updates.every((update) => update.workspaceId === 'w1' && update.path === 'a.png'))
    assert(f.stored.get('a.png')?.origin.by === 'edited' && f.stored.get('a.png')?.vision?.state === 'ready')
  } finally { await f.cleanup() }
})

test('analyses run one at a time by default and at the policy concurrency otherwise', async () => {
  for (const concurrency of [1, 2]) {
    let running = 0
    let most = 0
    const f = await fixture({ policy: async () => ({ ...POLICY, concurrency }) }, {
      analyze: async () => { running++; most = Math.max(most, running); await new Promise((resolve) => setTimeout(resolve, 15)); running--; return RESULT },
    })
    try {
      await f.vision.attachVision([1, 2, 3, 4].map((n) => ({ store: f.store, path: `p${n}.png`, bytes: PNG })))
      assert(most === concurrency, `concurrency ${concurrency}: ran ${most} at once`)
      for (const n of [1, 2, 3, 4]) assert((await f.read(`p${n}.png`))?.state === 'ready')
    } finally { await f.cleanup() }
  }
})

test('readVision: no record is null, a stale pending reads as failed, a fresh one stays pending', async () => {
  let clock = 1_000_000
  const f = await fixture({ now: () => clock })
  try {
    assert(await f.vision.readVision(f.store, 'none.png') === null)
    f.stored.set('p.png', { origin: { by: 'generated' }, lineage: [], vision: { version: 1, state: 'pending', at: clock, engine: 'e' } })
    assert((await f.vision.readVision(f.store, 'p.png'))?.state === 'pending')
    clock += POLICY.pendingStaleMs + 1
    const stale = await f.vision.readVision(f.store, 'p.png')
    assert(stale?.state === 'failed' && stale.error === VISION_STALE)
    assert(await f.vision.readVision(f.store, '../outside.png') === null, 'paths cannot leave the store')
    assert(await f.vision.readVision(f.store, 'notes.txt') === null, 'a path no plugin owns has none')
  } finally { await f.cleanup() }
})

test('readVision folds an old sidecar into the picture and deletes it', async () => {
  const f = await fixture()
  try {
    const old: VisionRecord = { version: 1, state: 'ready', at: Date.now(), engine: 'old', result: RESULT }
    await f.store.write(visionPathOf('s.png'), new TextEncoder().encode(JSON.stringify(old)), 'application/json', 1e6)
    const record = await f.vision.readVision(f.store, 's.png')
    assert(record?.state === 'ready' && record.engine === 'old', 'the sidecar is returned')
    assert(f.stored.get('s.png')?.vision?.state === 'ready', 'and kept in the metadata')
    assert(await f.store.read(visionPathOf('s.png'), 1e6) === null, 'and the sidecar is gone')
    assert((await f.vision.readVision(f.store, 's.png'))?.state === 'ready', 'later reads come from the metadata')
    await f.store.write(visionPathOf('junk.png'), new TextEncoder().encode('{not json'), 'application/json', 1e6)
    assert(await f.vision.readVision(f.store, 'junk.png') === null, 'an unreadable sidecar reads as none')
  } finally { await f.cleanup() }
})

test('analyzePicture returns the result without storing, and says why it cannot', async () => {
  const f = await fixture()
  try {
    assert((await f.vision.analyzePicture(PNG)).image.width === 8)
    assert((await f.store.list('')).length === 0, 'nothing stored')
  } finally { await f.cleanup() }
  const off = await fixture({ enabled: async () => false })
  try {
    let message = ''
    try { await off.vision.analyzePicture(PNG) } catch (error) { message = (error as Error).message }
    assert(message === VISION_OFF, message)
  } finally { await off.cleanup() }
})
