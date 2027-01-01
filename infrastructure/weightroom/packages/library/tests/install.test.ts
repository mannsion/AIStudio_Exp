import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { lstat, mkdir, mkdtemp, readFile, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { createHash } from 'node:crypto'
import type { MediaFetcher, Resolution, Source, Sources } from '../../core/mod.ts'
import type { LibraryApi } from '../../core/src/ports.ts'
import { startFakeServer } from '../../transfer/tests/fake-server.ts'
import { openLibrary } from '../mod.ts'
import { writeFakeSafetensors } from './safetensors-fixture.ts'

function noopProgress() {}

async function readFixturePayload(dtype: 'F16' | 'F32' = 'F16'): Promise<Uint8Array> {
  const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const path = `${dir}/fixture.safetensors`
  await writeFakeSafetensors(path, { 'lora_up.weight': { dtype, shape: [8, 8] } })
  return new Uint8Array(await readFile(path))
}

function makeResolution(file: Resolution['files'][number], overrides: Partial<Resolution> = {}): Resolution {
  return {
    source: { type: 'civitai', modelId: 1, versionId: 2 },
    name: 'Ink Wash Style',
    version: 'v1',
    kind: 'lora',
    family: 'illustrious',
    files: [file],
    selected: [file.path],
    meta: {
      triggerWords: ['ink wash'],
      tags: ['style'],
      nsfw: false,
      images: [],
      url: 'https://civitai.com/models/1',
      card: '# Ink Wash Style\n\nA test card.',
    },
    claims: [{ attr: 'family', value: 'illustrious', from: 'civitai.baseModel', weight: 0.8 }],
    ...overrides,
  }
}

const fakeMedia: MediaFetcher = async (_url) => ({ bytes: new Uint8Array([1, 2, 3, 4]), contentType: 'image/webp' })

test('install: downloads, classifies, writes card/media, and links the file', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })

    const file = {
      path: 'model.safetensors',
      name: 'model.safetensors',
      size: payload.length,
      sha256,
      format: 'safetensors' as const,
      primary: true,
      url: server.url,
    }
    const resolution = makeResolution(file, {
      meta: {
        triggerWords: ['ink wash'],
        tags: ['style'],
        nsfw: false,
        images: [{ url: 'https://example.com/preview.webp', nsfwLevel: 1, kind: 'image' }],
        url: 'https://civitai.com/models/1',
        card: '# Ink Wash Style\n\nA test card.',
      },
    })

    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        page: () => Promise.resolve({
          schema: 1, source: 'civitai', fetchedAt: '2026-01-01T00:00:00.000Z', url: 'https://civitai.com/models/1', raw: { id: 1, modelVersions: [] },
          gallery: [{ url: 'https://example.com/preview.webp', nsfwLevel: 1, kind: 'image' }, { url: 'https://example.com/gallery.webp', nsfwLevel: 1, kind: 'image', meta: { prompt: 'ink wash, a heron' } }],
        }),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }

    const record = await library.install(resolution, {
      sources,
      media: fakeMedia,
      progress: noopProgress,
      signal: new AbortController().signal,
    })

    assertEquals(record.name, 'Ink Wash Style')
    assertEquals(record.classification.kind, 'lora')
    assertEquals(record.classification.family, 'illustrious')
    assertEquals(record.files[0].sha256, sha256)
    assertEquals(record.links[0].folder, 'loras')
    assert(record.links[0].name.includes('model.safetensors'))
    assertEquals(record.card, `cards/${record.id}.md`)
    assertEquals(await readFile(`${home}/${record.card}`, 'utf8'), '# Ink Wash Style\n\nA test card.')
    assertEquals(record.page, `pages/${record.id}.json`)
    assertEquals(JSON.parse(await readFile(`${home}/${record.page}`, 'utf8')).raw, { id: 1, modelVersions: [] })
    assertEquals(record.media.map((item) => item.role), ['preview', 'gallery'], 'the gallery joins the version images, the shared one once')
    assertEquals(record.media[1].meta?.prompt, 'ink wash, a heron')

    const stored = new Uint8Array(await readFile(`${home}/${record.files[0].path}`))
    assertEquals(stored, payload)

    // new homes default views to hardlink (docs/design.md §5); check the link resolves rather
    // than hard-coding a link mechanism (symlink vs hardlink)
    const viewPath = `${home}/views/${record.links[0].view}/${record.links[0].folder}/${record.links[0].name}`
    assertEquals(new Uint8Array(await readFile(viewPath)), payload, 'the view link resolves to the stored file')
  } finally {
    await server.stop()
  }
})

test('install: dedupes by sha256 (hard-links instead of re-downloading)', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }

    const fileA = { path: 'model-a.safetensors', name: 'model-a.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }
    const recordA = await library.install(makeResolution(fileA), {
      sources,
      media: fakeMedia,
      progress: noopProgress,
      signal: new AbortController().signal,
    })
    const requestsAfterFirst = server.requests.length

    const fileB = { path: 'model-b.safetensors', name: 'model-b.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }
    const recordB = await library.install(makeResolution(fileB, { name: 'Ink Wash Style (repost)' }), {
      sources,
      media: fakeMedia,
      progress: noopProgress,
      signal: new AbortController().signal,
    })

    assertEquals(server.requests.length, requestsAfterFirst, 'the second install should not hit the network')
    const statA = await stat(`${home}/${recordA.files[0].path}`)
    const statB = await stat(`${home}/${recordB.files[0].path}`)
    assertEquals((statB as unknown as { ino: number }).ino, (statA as unknown as { ino: number }).ino)
  } finally {
    await server.stop()
  }
})

test('install: the same pinned files installed again (a repeated download, or two racing jobs) return the first record, not a second one', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const file = { path: 'model-a.safetensors', name: 'model-a.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }
    const options = { sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal }
    const first = await library.install(makeResolution(file), options)
    const requests = server.requests.length
    const again = await library.install(makeResolution(file), options)
    assertEquals(again.id, first.id)
    assertEquals(server.requests.length, requests, 'nothing is fetched again')
    assertEquals((await library.list({})).total, 1, 'one record for the same files')
  } finally {
    await server.stop()
  }
})

test('install: refuses a pickle file unless passed explicitly in options.files', async () => {
  const payload = new Uint8Array(16)
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const file = { path: 'legacy.ckpt', name: 'legacy.ckpt', size: payload.length, sha256, format: 'pickle' as const, primary: true, url: server.url }

    let threw = false
    try {
      await library.install(makeResolution(file), { sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal })
    } catch {
      threw = true
    }
    assert(threw, 'install should refuse a default-selected pickle file')

    const record = await library.install(makeResolution(file), {
      files: [file.path],
      sources,
      media: fakeMedia,
      progress: noopProgress,
      signal: new AbortController().signal,
    })
    assertEquals(record.files[0].format, 'pickle')
  } finally {
    await server.stop()
  }
})

test('install: classification.precision comes from the header, not just claims', async () => {
  const payload = await readFixturePayload('F32')
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const file = { path: 'model.safetensors', name: 'model.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }

    const record = await library.install(makeResolution(file), {
      sources,
      media: fakeMedia,
      progress: noopProgress,
      signal: new AbortController().signal,
    })

    assertEquals(record.classification.format, 'safetensors')
    assertEquals(record.classification.precision?.dominant, 'fp32')
  } finally {
    await server.stop()
  }
})

test('install: a view link that cannot be made fails the install loudly, with the model kept', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    // a file where the loras folder belongs: the link cannot be created
    await mkdir(`${home}/views/comfyui`, { recursive: true })
    await writeFile(`${home}/views/comfyui/loras`, 'in the way', 'utf8')
    const file = { path: 'model.safetensors', name: 'model.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const error = await library.install(makeResolution(file), { sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal }).then(() => null, (e: Error) => e)
    assert(error?.message.includes('view link(s) failed'), String(error))
    assertEquals((await library.list({})).total, 1, 'the downloaded model is still recorded')
  } finally {
    await server.stop()
  }
})

test('install: options.link overrides the kind/family default placement', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const file = { path: 'model.safetensors', name: 'model.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }
    const link = { view: 'comfyui' as const, folder: 'diffusion_models', name: 'qwen_image_2.1_bf16.safetensors' }

    const record = await library.install(makeResolution(file), { link, sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal })

    assertEquals(record.links, [link])
    const viewPath = `${home}/views/comfyui/diffusion_models/qwen_image_2.1_bf16.safetensors`
    assertEquals(new Uint8Array(await readFile(viewPath)), payload, 'the view link resolves to the stored file')
  } finally {
    await server.stop()
  }
})

test('install: an unsafe link is rejected before anything downloads', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      civitai: {
        id: 'civitai',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const file = { path: 'model.safetensors', name: 'model.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: server.url }

    for (const badLink of [
      { view: 'comfyui' as const, folder: '../escape', name: 'x.safetensors' },
      { view: 'comfyui' as const, folder: '/abs', name: 'x.safetensors' },
      { view: 'comfyui' as const, folder: 'loras', name: '..\\x.safetensors' },
      { view: 'comfyui' as const, folder: '', name: 'x.safetensors' },
      { view: 'other' as never, folder: 'loras', name: 'x.safetensors' },
    ]) {
      const error = await library.install(makeResolution(file), { link: badLink, sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal }).then(() => null, (e: Error) => e)
      assert(error, `expected ${JSON.stringify(badLink)} to be rejected`)
      assertEquals((await library.list({})).total, 0, 'nothing was downloaded or recorded')
    }
  } finally {
    await server.stop()
  }
})

test('install: asFolder stores the selection under one directory record, stripping a shared leading subfolder', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      hf: {
        id: 'hf',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    // An HF repo that wraps its diffusers pipeline in a named subfolder, as Hunyuan3D-2's does.
    const modelIndex = { path: 'hunyuan3d-paint-v2-0/model_index.json', name: 'model_index.json', size: payload.length, sha256, format: 'other' as const, url: server.url }
    const unetConfig = { path: 'hunyuan3d-paint-v2-0/unet/config.json', name: 'config.json', size: payload.length, sha256, format: 'other' as const, url: server.url }
    const link = { view: 'comfyui' as const, folder: 'diffusers', name: 'hunyuan3d-paint-v2-0' }

    const resolution = makeResolution(modelIndex, {
      source: { type: 'hf', repo: 'tencent/Hunyuan3D-2', commit: 'a'.repeat(40), paths: [modelIndex.path, unetConfig.path] },
      files: [modelIndex, unetConfig],
      selected: [modelIndex.path, unetConfig.path],
    })

    const record = await library.install(resolution, { asFolder: true, link, sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal })

    assertEquals(record.files.length, 1)
    assertEquals(record.files[0].format, 'folder')
    assertEquals(record.files[0].role, 'model')
    assertEquals(record.files[0].sha256, null)
    assertEquals(record.files[0].size, payload.length * 2)
    assertEquals(record.files[0].path, `store/${record.id}`)
    assertEquals(record.links, [link])

    // the shared 'hunyuan3d-paint-v2-0/' prefix is stripped: the pipeline sits at the folder's own root
    assertEquals(new Uint8Array(await readFile(`${home}/store/${record.id}/model_index.json`)), payload)
    assertEquals(new Uint8Array(await readFile(`${home}/store/${record.id}/unet/config.json`)), payload)
    await lstat(`${home}/store/${record.id}/hunyuan3d-paint-v2-0`).then(
      () => { throw new Error('the common subfolder should not exist on disk') },
      () => {},
    )

    const viewPath = `${home}/views/comfyui/diffusers/hunyuan3d-paint-v2-0`
    const viewStat = await lstat(viewPath)
    assert(viewStat.isDirectory(), 'a folder model links as a directory')
    assertEquals(new Uint8Array(await readFile(`${viewPath}/model_index.json`)), payload, 'the view link resolves to a folder with the pipeline at its root')
    assertEquals(new Uint8Array(await readFile(`${viewPath}/unet/config.json`)), payload)
  } finally {
    await server.stop()
  }
})

test('install: a single flat file selected into a folder model stays at the folder root', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const server = startFakeServer(payload)
  try {
    const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
    const library: LibraryApi = await openLibrary(home, { create: true })
    const sources: Sources = {
      hf: {
        id: 'hf',
        search: () => Promise.reject(new Error('unused')),
        detail: () => Promise.reject(new Error('unused')),
        resolve: () => Promise.reject(new Error('unused')),
        bytes: (f) => server.byteSource(f.sha256, f.gitOid),
      } satisfies Source,
    }
    const config = { path: 'config.json', name: 'config.json', size: payload.length, sha256, format: 'other' as const, url: server.url }
    const link = { view: 'llm' as const, folder: 'skintokens', name: 'Qwen3-0.6B' }

    const resolution = makeResolution(config, {
      source: { type: 'hf', repo: 'Qwen/Qwen3-0.6B', commit: 'b'.repeat(40), paths: [config.path] },
    })

    const record = await library.install(resolution, { asFolder: true, link, sources, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal })

    assertEquals(record.files[0].format, 'folder')
    assertEquals(new Uint8Array(await readFile(`${home}/store/${record.id}/config.json`)), payload, 'no directory to strip: the lone file stays at the folder root')
  } finally {
    await server.stop()
  }
})

test('install: --from adopts a local file whose sha256 matches (moving it), and refuses one that does not', async () => {
  const payload = await readFixturePayload()
  const sha256 = createHash('sha256').update(payload).digest('hex')
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const local = await mkdtemp(join(tmpdir(), 'wr-test-'))
  await writeFile(`${local}/model.safetensors`, payload)
  const library = await openLibrary(home, { create: true })
  const file = { path: 'model.safetensors', name: 'model.safetensors', size: payload.length, sha256, format: 'safetensors' as const, primary: true, url: 'https://civitai.com/x' }
  const neverFetch: Sources = {
    civitai: {
      id: 'civitai',
      search: () => Promise.reject(new Error('unused')),
      detail: () => Promise.reject(new Error('unused')),
      resolve: () => Promise.reject(new Error('unused')),
      bytes: () => { throw new Error('a matching local file must not be downloaded') },
    } satisfies Source,
  }
  const record = await library.install(makeResolution(file), { sources: neverFetch, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal, from: { dir: local, move: true } })
  assertEquals(new Uint8Array(await readFile(`${home}/${record.files[0].path}`)), payload)
  assertEquals(await stat(`${local}/model.safetensors`).then(() => true, () => false), false, 'moved, not copied')
  assertEquals(record.card, `cards/${record.id}.md`, 'metadata still comes from the source')

  const other = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const tampered = payload.slice()
  tampered[tampered.length - 1] ^= 1
  await writeFile(`${other}/model.safetensors`, tampered)
  const home2 = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const library2 = await openLibrary(home2, { create: true })
  const error = await library2.install(makeResolution(file), { sources: neverFetch, media: fakeMedia, progress: noopProgress, signal: new AbortController().signal, from: { dir: other, move: true } }).then(() => null, (e: Error) => e)
  assert(error?.message.includes('is not model.safetensors'), String(error))
  assertEquals(await stat(`${other}/model.safetensors`).then(() => true, () => false), true, 'a mismatching file is left where it is')
})

test('displayName: Hugging Face files are named after themselves, the repo goes into the version line', async () => {
  const { displayName } = await import('../src/install.ts')
  const hf = (paths: string[]) => ({ name: 'Comfy-Org/Qwen-Image-2.1', version: 'cb504a4', source: { type: 'hf' as const, repo: 'Comfy-Org/Qwen-Image-2.1', commit: 'c'.repeat(40), paths } })
  assertEquals(displayName(hf([]), 'diffusion_models/qwen_image_2.1_bf16.safetensors'), { name: 'qwen_image_2.1_bf16', version: 'Comfy-Org/Qwen-Image-2.1 · cb504a4' })
  assertEquals(displayName(hf([]), 'Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-00001-of-00002.gguf').name, 'Qwen3.8-Flash-Next-Uncensored-IQ3_XXS')
  assertEquals(displayName(hf([]), 'x', { view: 'comfyui', folder: 'diffusers', name: 'hunyuan3d-paint-v2-0' }).name, 'hunyuan3d-paint-v2-0')
  assertEquals(displayName({ name: 'Nova Anime XL', version: 'IL v19.0', source: { type: 'civitai', modelId: 1, versionId: 2 } }, 'nova.safetensors'), { name: 'Nova Anime XL', version: 'IL v19.0' })
})
