import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../../support/settings.ts'
import { createDiskFileStore } from '../../../src/server/storage/file-store.ts'
import { encodePng } from '../../../src/server/image-runs/thumbnail.ts'
import { createScratchStore } from '../../../src/plugins/video/scratch/server/store.ts'
import { createScratchService, type ScratchServiceDeps } from '../../../src/plugins/video/scratch/server/service.ts'
import { newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { uuidv7 } from '../../../src/lib/ids.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const png = (width = 4, height = 3) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(100) })
/** Waits for the session sync an H3Test runs after a change (it is queued, not awaited by the call that made it). */
async function until(check: () => Promise<boolean>, ms = 3000): Promise<void> {
  const until = Date.now() + ms
  while (Date.now() < until) { if (await check()) return; await new Promise((resolve) => setTimeout(resolve, 20)) }
  throw new Error('The session did not settle in time.')
}

/** The real service on a temporary workspace: only the file work and the session sync run. */
async function withService(run: (context: { store: ReturnType<typeof createScratchStore>; service: ReturnType<typeof createScratchService> }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-video-h3test-'))
  try {
    const store = createScratchStore(createDiskFileStore(root))
    const jobs = { settle: async () => {}, list: () => [], quietFrame: async () => { throw new Error('no take here') } } as unknown as ScratchServiceDeps['jobs']
    const service = createScratchService({
      store, jobs, policies: async () => TEST_POLICIES, workspaceId: () => 'w', defaultMode: async () => 'quality',
      forgetAgent: async () => {}, modes: async () => [], videoOptions: async () => ({ loras: [], embeddings: [], checkpoints: [] }),
      prepareCheckpoint: async () => { throw new Error('unused') }, musicOptions: async () => { throw new Error('unused') }, lookOptions: async () => { throw new Error('unused') },
    })
    await run({ store, service })
  } finally {
    // let a sync the last call queued finish before its files go
    await new Promise((resolve) => setTimeout(resolve, 250))
    await rm(root, { recursive: true, force: true })
  }
}

test('an H3Test follower keeps the references the user places and removes', async () => withService(async ({ store, service }) => {
  const session = await store.create(newSession({ id: uuidv7(), name: 'H3Test', mode: 'quality', now: 1, kind: 'test' }))
  const made = await service.change(session.id, { kind: 'addRow' })
  const [first, second] = made.rows
  const picture = async (label: string) => {
    const item = await store.createMedia(session.id, { kind: 'picture', label, origin: { by: 'upload', filename: `${label}.png` } })
    await store.saveMediaFile(session.id, item.id, png(), { ext: 'png', type: 'image/png', width: 4, height: 3, seconds: null, audio: null })
    return item
  }
  const girl = await picture('Girl')
  const extra = await picture('Extra')
  await service.placeInRow(session.id, first!.id, { media: girl.id, role: 'picture' })
  // the first read brings the follower in line: it takes the girl
  await service.view(session.id)
  await until(async () => (await store.session(session.id))!.rows[1]!.media.pictures.length === 1)
  let rows = (await store.session(session.id))!.rows
  assert(rows[1]!.media.pictures[0]!.key === girl.id && !rows[1]!.ownPictures, 'the follower takes the video above’s reference')

  // a reference the user adds stays, beside the one it followed
  await service.placeInRow(session.id, second!.id, { media: extra.id, role: 'picture' })
  await until(async () => (await store.session(session.id))!.rows[1]!.ownPictures === true)
  await until(async () => (await store.session(session.id))!.rows[1]!.media.pictures.length === 2)
  rows = (await store.session(session.id))!.rows
  assert(rows[1]!.media.pictures.map((one) => one.key).join() === `${girl.id},${extra.id}`, JSON.stringify(rows[1]!.media.pictures))

  // and a reference the user takes off does not come back from the video above
  await service.unplaceInRow(session.id, second!.id, { role: 'picture', index: 0 })
  await until(async () => (await store.session(session.id))!.rows[1]!.media.pictures.length === 1)
  rows = (await store.session(session.id))!.rows
  assert(rows[1]!.media.pictures[0]!.key === extra.id, JSON.stringify(rows[1]!.media.pictures))
}))
