import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { createForgeStore } from '../../src/plugins/model-studio/server/session-store.ts'
import { createForgePictureAdapter } from '../../src/plugins/model-studio/server/pictures.ts'
import { forgePictureRef, parseForgePictureRef } from '../../src/plugins/model-studio/domain/picture.ts'
import { maskImage, renderImage } from '../../src/plugins/model-studio/contracts/storage.ts'
import { registerPictureAdapter, updatePicture } from '../../src/server/pictures/index.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import type { ForgeRecipe } from '../../src/plugins/model-studio/contracts/types.ts'
import type { VisionRecord } from '../../src/lib/vision/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function tempDir(run: (root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-forge-pictures-'))
  try { await run(root) } finally { await rm(root, { recursive: true, force: true }) }
}

/** Smallest complete PNG: signature, IHDR, IDAT, IEND (1×1). */
const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='), (c) => c.charCodeAt(0))
const policies = async () => structuredClone(TEST_POLICIES)

test('forge renders are pictures: made ones carry metadata, vision is written through the store, masks are not pictures', () => tempDir(async (root) => {
  const store = createDiskFileStore(root)
  const forge = createForgeStore(store, policies)
  const adapter = createForgePictureAdapter(policies)
  registerPictureAdapter(adapter)

  const session = await forge.createSession({ name: 'Test', line: 'qwen-image:qwen-image' })
  const recipe: ForgeRecipe = {
    prompt: 'a red hat', negative: 'blurry', seed: 11, setup: { model: 'qwen.safetensors', steps: 8, size: null, sampler: null },
    rack: [{ lora: 'a.safetensors', sha256: 'aa', name: 'A', strength: 0.8, muted: false, blocks: null, components: null }],
  }
  const id = uuidv7()
  await forge.addRenders(session.id, [{ id, recipe, label: 'Hat', tags: ['manual'] }])
  const ref = forgePictureRef(session.id, id)
  assert(await adapter.metadata(store, ref) === null, 'a queued render is not a picture yet')

  await forge.startRender(session.id, id, { workflow: 'qwen-image-forge', parameters: {} })
  await forge.completeRender(session.id, id, PNG, {})

  const path = renderImage(session.id, id)
  assert(adapter.pathOf(ref) === path && JSON.stringify(adapter.refOf(path)) === JSON.stringify(ref))
  assert(adapter.refOf(maskImage(session.id, id, uuidv7())) === null, 'a mask is not a picture')
  assert(parseForgePictureRef({ source: 'forge-render', ref: 'x/y' }) === null)

  const metadata = await adapter.metadata(store, ref)
  assert(metadata?.origin.by === 'generated' && metadata.lineage.length === 0 && metadata.width === 1, 'generated')
  assert(metadata.made?.prompt === 'a red hat' && metadata.made.seed === 11 && metadata.made.steps === 8 && metadata.made.model === 'qwen.safetensors')
  assert(metadata.made.loras.length === 1 && metadata.made.loras[0]!.name === 'A' && metadata.label === 'Hat')

  const vision = { state: 'unavailable', at: 1, reason: 'test' } as unknown as VisionRecord
  assert(await updatePicture(store, ref, { vision }, null) === true)
  assert((await adapter.metadata(store, ref))?.vision?.state === 'unavailable')
  assert((await forge.render(session.id, id))?.picture?.vision?.state === 'unavailable', 'kept in the render record')
  assert(await updatePicture(store, forgePictureRef(session.id, uuidv7()), { vision }, null) === false)
}))
