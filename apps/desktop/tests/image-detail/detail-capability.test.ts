import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import { createDetailStore } from '../../src/plugins/image-edit/server/detail/detail-store.ts'
import { createImageDetailServer } from '../../src/plugins/image-edit/server/detail/detail-capability.ts'
import { copiedPicture } from '../../src/lib/pictures/carry.ts'
import type { PictureMetadata, PictureRef } from '../../src/lib/pictures/types.ts'
import type { VisionRecord } from '../../src/lib/vision/types.ts'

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

const png = (width = 4, height = 3) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(128) })

const vision: VisionRecord = { version: 1, state: 'unavailable', at: 1, reason: 'test' }

/** What the picture registry would answer: ready pictures by ref (with a vision record), nothing for any other. */
function metadataOf(ref: PictureRef, label: string): PictureMetadata {
  return {
    schema: 'aistudio.picture/1', ref, label, width: 8, height: 6, bytes: 3, contentType: 'image/png', createdAt: 1, made: null,
    origin: { by: 'generated' }, lineage: [], vision,
  }
}

async function withServer(run: (ctx: { server: ReturnType<typeof createImageDetailServer>; store: ReturnType<typeof createDetailStore>; ready: PictureRef[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-detail-capability-test-'))
  try {
    const store = createDetailStore(createDiskFileStore(root), async () => TEST_POLICIES)
    const ready: PictureRef[] = [
      { source: 'scratch-image', ref: `${uuidv7()}/${uuidv7()}` },
      { source: 'edit-version', ref: `${uuidv7()}/${uuidv7()}/${uuidv7()}` },
      { source: 'scratch-media', ref: `${uuidv7()}/${uuidv7()}` },
    ]
    const server = createImageDetailServer({
      store,
      copy: async (ref) => ready.some((item) => item.source === ref.source && item.ref === ref.ref)
        ? { png: png(8, 6), stored: copiedPicture(metadataOf(ref, 'Source'), 5) }
        : null,
    })
    await run({ server, store, ready })
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

test('send makes a named session: the first picture is main, the rest are references named from their labels', () => withServer(async ({ server, store, ready }) => {
  const [first, second, third] = ready as [PictureRef, PictureRef, PictureRef]
  const { sessionId } = await server.send([
    { kind: 'picture', ref: first, label: 'A man in a coat' },
    { kind: 'picture', ref: second, label: 'Red hat' },
    { kind: 'picture', ref: third, label: 'Red hat' },
  ], { session: { new: 'Hat test' }, firstAs: 'main' })
  const session = (await store.session(sessionId))!
  assert(session.name === 'Hat test' && session.versions.length === 1 && session.main === session.versions[0].id && session.original === session.main)
  assert(session.versions[0].origin?.by === 'picture' && session.versions[0].label === 'A man in a coat')
  assert(session.references.map((item) => item.name).join() === 'red-hat,red-hat-2', session.references.map((item) => item.name).join())
  assert(session.references.every((item) => item.origin.by === 'picture'))
  assert((await server.sessions()).map((item) => item.name).join() === 'Hat test')
}))

test('a copy keeps vision and judge and adds a copied lineage step naming its source', () => withServer(async ({ server, store, ready }) => {
  const source = ready[0]!
  const { sessionId } = await server.send([{ kind: 'picture', ref: source, label: 'Car' }], { session: { new: 'Cars' }, firstAs: 'main' })
  const picture = (await store.session(sessionId))!.versions[0]!.picture
  assert(picture?.vision?.state === 'unavailable', 'vision travels with the copy')
  const step = picture.lineage.at(-1)
  assert(step?.how === 'copied' && step.ref.source === source.source && step.ref.ref === source.ref, 'one copied step names the source')
}))

test('send into an existing session as references leaves its main picture alone', () => withServer(async ({ server, store, ready }) => {
  const made = await store.createSession({ name: 'Existing' })
  const first = await server.send([{ kind: 'picture', ref: ready[2]!, label: 'Frame' }], { session: { id: made.id }, firstAs: 'main' })
  assert(first.sessionId === made.id)
  const before = (await store.session(made.id))!.main
  await server.send([{ kind: 'picture', ref: ready[0]!, label: 'Car' }], { session: { id: made.id }, firstAs: 'reference' })
  const after = (await store.session(made.id))!
  assert(after.main === before && after.references.length === 1 && after.references[0].name === 'car')
}))

test('a picture that cannot be read refuses the send before a session is made', () => withServer(async ({ server, store, ready }) => {
  const gone: PictureRef = { source: 'edit-version', ref: `${uuidv7()}/${uuidv7()}/${uuidv7()}` }
  await rejects(() => server.send([{ kind: 'picture', ref: gone, label: 'Gone' }], { session: { new: 'X' }, firstAs: 'main' }), 'no longer exists')
  await rejects(() => server.send([{ kind: 'picture', ref: ready[0]!, label: 'Fine' }, { kind: 'picture', ref: gone, label: 'Gone' }], { session: { new: 'X' }, firstAs: 'main' }), 'no longer exists')
  await rejects(() => server.send([], { session: { new: 'X' }, firstAs: 'main' }), 'nothing to send')
  await rejects(() => server.send([{ kind: 'picture', ref: ready[0]!, label: 'Frame' }], { session: { id: uuidv7() }, firstAs: 'main' }), 'no longer exists')
  assert((await store.sessions()).length === 0, 'no session is left behind')
}))
