import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { createHash } from 'node:crypto'
import { openLibrary } from '../mod.ts'
import { buildSafetensorsBytes } from '../../formats/tests/helpers.ts'
import { makeRecord, seedRecord, seedStoreFile } from './fixtures.ts'

function noopProgress() {}

test('verify: re-hashes files and reports ok/failed, setting verifiedAt', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const goodContent = new TextEncoder().encode('good content')
  const goodSha = createHash('sha256').update(goodContent).digest('hex')
  const good = makeRecord({
    id: '01JGOOD00000000000000000A',
    files: [{ path: 'store/01JGOOD00000000000000000A/model.safetensors', name: 'model.safetensors', size: goodContent.length, sha256: goodSha, role: 'model', format: 'safetensors' }],
  })
  const bad = makeRecord({
    id: '01JBAD000000000000000000B',
    files: [{ path: 'store/01JBAD000000000000000000B/model.safetensors', name: 'model.safetensors', size: 7, sha256: 'f'.repeat(64), role: 'model', format: 'safetensors' }],
  })
  await seedRecord(home, good)
  await seedRecord(home, bad)
  await seedStoreFile(home, 'store/01JGOOD00000000000000000A/model.safetensors', goodContent)
  await seedStoreFile(home, 'store/01JBAD000000000000000000B/model.safetensors', new TextEncoder().encode('corrupt'))

  const library = await openLibrary(home, { create: true })
  const result = await library.verify('all', { progress: noopProgress, signal: new AbortController().signal })

  assertEquals(result.ok, [good.id])
  assertEquals(result.failed.map((f) => f.id), [bad.id])

  const reread = await library.get(good.id)
  assertEquals(typeof reread!.verifiedAt, 'string')
})

test('verify: a file without a hash (e.g. a pickle imported earlier) gets one recorded and becomes findable', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const content = new TextEncoder().encode('pickle bytes, read but never unpickled')
  const sha = createHash('sha256').update(content).digest('hex')
  const record = makeRecord({
    id: '01JPICKLE000000000000000C',
    files: [{ path: 'store/01JPICKLE000000000000000C/sam.pth', name: 'sam.pth', size: content.length, sha256: null, role: 'model', format: 'pickle' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, 'store/01JPICKLE000000000000000C/sam.pth', content)

  const library = await openLibrary(home, { create: true })
  const result = await library.verify('all', { progress: noopProgress, signal: new AbortController().signal })
  assertEquals(result.ok, [record.id])
  assertEquals((await library.get(record.id))!.files[0].sha256, sha)
  assertEquals((await library.findBySha256(sha))?.id, record.id)
})

test('verify: files that now read as another kind reclassify the record and move its default link', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const content = buildSafetensorsBytes({ metadata: {}, tensors: [
    { name: 'model.diffusion_model.double_blocks.0.img_attn.qkv.weight', dtype: 'BF16', shape: [4, 4] },
    { name: 'model.diffusion_model.single_blocks.0.linear1.weight', dtype: 'BF16', shape: [4, 4] },
  ] })
  const sha = createHash('sha256').update(content).digest('hex')
  const record = makeRecord({
    id: '01JDIT0000000000000000000D',
    files: [{ path: 'store/01JDIT0000000000000000000D/fluxed.safetensors', name: 'fluxed.safetensors', size: content.length, sha256: sha, role: 'model', format: 'safetensors' }],
    classification: {
      kind: 'checkpoint', family: 'flux1-dev', format: 'safetensors', precision: null, confidence: 0.9, conflicts: [],
      claims: [{ attr: 'kind', value: 'checkpoint', from: 'civitai.type', weight: 0.9 }, { attr: 'family', value: 'flux1-dev', from: 'civitai.baseModel', weight: 0.8 }],
    },
    links: [{ view: 'comfyui', folder: 'checkpoints', name: 'flux1.d/fluxed.safetensors' }],
  })
  await seedRecord(home, record)
  await seedStoreFile(home, record.files[0].path, content)

  const library = await openLibrary(home, { create: true })
  const result = await library.verify([record.id], { progress: noopProgress, signal: new AbortController().signal })
  assertEquals(result.ok, [record.id])
  const reread = (await library.get(record.id))!
  assertEquals(reread.classification.kind, 'diffusion-model')
  assertEquals(reread.classification.family, 'flux1-dev')
  assertEquals(reread.links.map((link) => link.folder), ['diffusion_models'])
})
