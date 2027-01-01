import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { lstat, mkdtemp, readFile, readlink, realpath, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { openLibrary } from '../mod.ts'
import { makeRecord, seedRecord, seedStoreFile } from './fixtures.ts'

test('syncViews: symlink mode creates relative links, is idempotent, and removes stale entries', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01CCCCCCCCCCCCCCCCCCCCCCCC',
    files: [{ path: 'store/01CCCCCCCCCCCCCCCCCCCCCCCC/model.safetensors', name: 'model.safetensors', size: 5, sha256: null, role: 'model', format: 'safetensors' }],
    links: [{ view: 'comfyui', folder: 'loras', name: 'illustrious/model.safetensors' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01CCCCCCCCCCCCCCCCCCCCCCCC/model.safetensors', new TextEncoder().encode('hello'))

  const library = await openLibrary(home, { create: true })
  library.config.views.comfyui.mode = 'symlink' // new homes default to hardlink; this test is specifically about symlink mode
  const results = await library.syncViews()
  const comfy = results.find((r) => r.view === 'comfyui')!
  assertEquals(comfy.created, 1)
  assertEquals(comfy.errors, [])

  const viewPath = `${home}/views/comfyui/loras/illustrious/model.safetensors`
  const stat = await lstat(viewPath)
  assert(stat.isSymbolicLink())
  const linkTarget = await readlink(viewPath)
  assert(!linkTarget.startsWith('/'), 'symlink target should be relative')
  const content = await readFile(viewPath, 'utf8')
  assertEquals(content, 'hello')

  // idempotent
  const again = await library.syncViews()
  const comfyAgain = again.find((r) => r.view === 'comfyui')!
  assertEquals(comfyAgain.created, 0)
  assertEquals(comfyAgain.unchanged, 1)

  // stale removal
  await library.remove(record.id, { files: true })
  await assertRejects(() => lstat(viewPath))
})

test('syncViews: hardlink mode links files (same inode)', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01DDDDDDDDDDDDDDDDDDDDDDDD',
    files: [{ path: 'store/01DDDDDDDDDDDDDDDDDDDDDDDD/model.safetensors', name: 'model.safetensors', size: 5, sha256: null, role: 'model', format: 'safetensors' }],
    links: [{ view: 'comfyui', folder: 'loras', name: 'qwen-image/model.safetensors' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01DDDDDDDDDDDDDDDDDDDDDDDD/model.safetensors', new TextEncoder().encode('world'))

  const library = await openLibrary(home, { create: true })
  library.config.views.comfyui.mode = 'hardlink'
  await library.syncViews()

  const viewPath = `${home}/views/comfyui/loras/qwen-image/model.safetensors`
  const srcStat = await stat(`${home}/store/01DDDDDDDDDDDDDDDDDDDDDDDD/model.safetensors`)
  const viewStat = await stat(viewPath)
  assertEquals((viewStat as unknown as { ino: number }).ino, (srcStat as unknown as { ino: number }).ino)
})

test('syncViews: every file of a non-directory record gets linked (sharded-style bundle)', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01FFFFFFFFFFFFFFFFFFFFFFFF',
    files: [
      { path: 'store/01FFFFFFFFFFFFFFFFFFFFFFFF/shard-00001-of-00002.gguf', name: 'shard-00001-of-00002.gguf', size: 5, sha256: null, role: 'model', format: 'gguf' },
      { path: 'store/01FFFFFFFFFFFFFFFFFFFFFFFF/shard-00002-of-00002.gguf', name: 'shard-00002-of-00002.gguf', size: 5, sha256: null, role: 'model', format: 'gguf' },
    ],
    links: [{ view: 'llm', folder: 'qwen3.8-flash-next', name: 'shard-00001-of-00002.gguf' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01FFFFFFFFFFFFFFFFFFFFFFFF/shard-00001-of-00002.gguf', new TextEncoder().encode('one'))
  await seedStoreFile(home, 'store/01FFFFFFFFFFFFFFFFFFFFFFFF/shard-00002-of-00002.gguf', new TextEncoder().encode('two'))

  const library = await openLibrary(home, { create: true })
  library.config.views.llm.mode = 'symlink'
  const results = await library.syncViews()
  const llm = results.find((r) => r.view === 'llm')!
  assertEquals(llm.created, 2)
  assertEquals(llm.errors, [])

  assertEquals(await readFile(`${home}/views/llm/qwen3.8-flash-next/shard-00001-of-00002.gguf`, 'utf8'), 'one')
  assertEquals(await readFile(`${home}/views/llm/qwen3.8-flash-next/shard-00002-of-00002.gguf`, 'utf8'), 'two')
})

test('syncViews: a "folder"-format record links the whole directory, same as diffusers', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01GGGGGGGGGGGGGGGGGGGGGGGG',
    files: [{ path: 'store/01GGGGGGGGGGGGGGGGGGGGGGGG', name: 'Qwen3-0.6B', size: 10, sha256: null, role: 'model', format: 'folder' }],
    links: [{ view: 'comfyui', folder: 'skintokens', name: 'Qwen3-0.6B' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01GGGGGGGGGGGGGGGGGGGGGGGG/config.json', new TextEncoder().encode('{}'))

  const library = await openLibrary(home, { create: true }) // default: hardlink
  await library.syncViews()

  const viewPath = `${home}/views/comfyui/skintokens/Qwen3-0.6B`
  const stat = await lstat(viewPath)
  assert(stat.isDirectory() && !stat.isSymbolicLink())
  assertEquals(await readFile(`${viewPath}/config.json`, 'utf8'), '{}')
})

test('syncViews: switching symlink to hardlink (and back) replaces every entry, not just missing ones', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01HHHHHHHHHHHHHHHHHHHHHHHH',
    files: [{ path: 'store/01HHHHHHHHHHHHHHHHHHHHHHHH/model.safetensors', name: 'model.safetensors', size: 5, sha256: null, role: 'model', format: 'safetensors' }],
    links: [{ view: 'comfyui', folder: 'vae', name: 'model.safetensors' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01HHHHHHHHHHHHHHHHHHHHHHHH/model.safetensors', new TextEncoder().encode('hello'))

  const library = await openLibrary(home, { create: true })
  library.config.views.comfyui.mode = 'symlink'
  await library.syncViews()
  const viewPath = `${home}/views/comfyui/vae/model.safetensors`
  assert((await lstat(viewPath)).isSymbolicLink())

  const results = await library.setViewModes({ comfyui: 'hardlink' })
  assertEquals(library.config.views.comfyui.mode, 'hardlink')
  const comfy = results.find((r) => r.view === 'comfyui')!
  assertEquals(comfy.created, 1) // the old symlink entry does not count as "already correct"

  const afterSwitch = await lstat(viewPath)
  assert(!afterSwitch.isSymbolicLink(), 'should now be a real hard link, not the old symlink')
  const srcStat = await stat(`${home}/store/01HHHHHHHHHHHHHHHHHHHHHHHH/model.safetensors`)
  assertEquals((afterSwitch as unknown as { ino: number }).ino, (srcStat as unknown as { ino: number }).ino)

  // persisted to weightroom.json
  const saved = JSON.parse(await readFile(`${home}/weightroom.json`, 'utf8'))
  assertEquals(saved.views.comfyui.mode, 'hardlink')

  // switching back replaces it again
  const back = await library.setViewModes({ comfyui: 'symlink' })
  assertEquals(back.find((r) => r.view === 'comfyui')!.created, 1)
  assert((await lstat(viewPath)).isSymbolicLink())
})

test('addLink: adds a second view link to a record and syncs it, idempotently', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01JJJJJJJJJJJJJJJJJJJJJJJJ',
    files: [{ path: 'store/01JJJJJJJJJJJJJJJJJJJJJJJJ/sdxl_vae.safetensors', name: 'sdxl_vae.safetensors', size: 5, sha256: 'abc123', role: 'model', format: 'safetensors' }],
    links: [{ view: 'comfyui', folder: 'vae', name: 'sdxl/sdxl_vae.safetensors' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01JJJJJJJJJJJJJJJJJJJJJJJJ/sdxl_vae.safetensors', new TextEncoder().encode('hello'))

  const library = await openLibrary(home, { create: true })
  const updated = await library.addLink(record.id, { view: 'comfyui', folder: 'vae', name: 'sdxl_vae.safetensors' })
  assertEquals(updated.links.length, 2)

  assert(await lstat(`${home}/views/comfyui/vae/sdxl/sdxl_vae.safetensors`).then(() => true))
  assert(await lstat(`${home}/views/comfyui/vae/sdxl_vae.safetensors`).then(() => true))

  // idempotent: adding the same link again does not duplicate it
  const again = await library.addLink(record.id, { view: 'comfyui', folder: 'vae', name: 'sdxl_vae.safetensors' })
  assertEquals(again.links.length, 2)

  await assertRejects(() => library.addLink(record.id, { view: 'comfyui', folder: '/abs', name: 'x.safetensors' }))
  await assertRejects(() => library.addLink(record.id, { view: 'comfyui', folder: 'vae', name: '../x.safetensors' }))
})

test('syncViews: diffusers directory gets one link to the directory', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const record = makeRecord({
    id: '01EEEEEEEEEEEEEEEEEEEEEEEE',
    files: [{ path: 'store/01EEEEEEEEEEEEEEEEEEEEEEEE', name: 'my-diffusers-model', size: 10, sha256: null, role: 'model', format: 'diffusers' }],
    links: [{ view: 'comfyui', folder: 'diffusers', name: 'my-diffusers-model' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01EEEEEEEEEEEEEEEEEEEEEEEE/model_index.json', new TextEncoder().encode('{}'))
  await seedStoreFile(home, 'store/01EEEEEEEEEEEEEEEEEEEEEEEE/unet/config.json', new TextEncoder().encode('{}'))

  const library = await openLibrary(home, { create: true })
  library.config.views.comfyui.mode = 'symlink' // new homes default to hardlink; this test is specifically about symlink mode
  await library.syncViews()

  const viewPath = `${home}/views/comfyui/diffusers/my-diffusers-model`
  const stat = await lstat(viewPath)
  assert(stat.isSymbolicLink())
  const resolved = await realpath(viewPath)
  const indexText = await readFile(`${resolved}/model_index.json`, 'utf8')
  assertEquals(indexText, '{}')
})
