import { stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { createClient } from '../../client/mod.ts'
import { safetensorsHeader } from '../../formats/mod.ts'
import type { Job } from '../../core/src/types.ts'
import { until, withServer } from './helpers.ts'

/** The server side of Merge Exp: `inbox/merge`, a merge through `POST /api/models/local`, `GET /api/models/:id/tensors` and `GET /api/variants`. */

function tinyModel(seed: number): Uint8Array {
  const names = ['layers.0.weight', 'layers.1.bias']
  const header = safetensorsHeader([
    { name: names[0], dtype: 'BF16', shape: [2, 2], byteLength: 8 },
    { name: names[1], dtype: 'BF16', shape: [2], byteLength: 4 },
  ], { format: 'pt', 'modelspec.title': 'Tiny' })
  return new Uint8Array([...header, ...new Uint8Array(12).fill(seed)])
}

test('the server creates inbox/merge, registers a merge, and lists its tensors and the variants', () => withServer(async ({ url, token, home }) => {
  assert((await stat(join(home, 'inbox', 'merge'))).isDirectory())
  const client = createClient({ baseUrl: url, token })
  const finished = (id: string) => until(async () => {
    const job = await client.job(id)
    return job.state === 'done' || job.state === 'failed' ? job : null
  })
  const body = {
    via: 'merge' as const, kind: 'diffusion-model' as const, file: 'merge/tiny.safetensors', name: 'Tiny Merge', family: 'qwen-image-2.1',
    parents: [{ sha256: 'd'.repeat(64), name: 'Gone Base', role: 'base' as const, weight: 1 }], recipe: { method: 'weighted_sum' },
  }

  // refused up front
  for (const bad of [{ ...body, kind: 'controlnet' }, { ...body, kind: undefined }, { ...body, via: 'nope' }, { ...body, parents: undefined }]) {
    const response = await fetch(`${url}/api/models/local`, { method: 'POST', headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify(bad) })
    assertEquals(response.status, 400, JSON.stringify(bad))
  }

  await writeFile(join(home, 'inbox', 'merge', 'tiny.safetensors'), tinyModel(3))
  const done: Job = await finished((await client.registerLocal(body)).job.id)
  assertEquals(done.state, 'done', done.error)
  const id = done.modelIds[0]
  const view = await client.model(id)
  assertEquals(view.record.source, { type: 'local', by: 'aistudio-merge', id })
  assertEquals(view.record.origin.via, 'merge')
  assertEquals(view.record.links[0].folder, 'diffusion_models')
  assert((await client.cardText(id)).includes('Merged in AIStudio (weighted_sum)'))
  const listed = (await client.models({ all: true })).items.find((item) => item.id === id)
  assertEquals(listed?.mergedFrom?.method, 'weighted_sum')

  // the header of the record's file, no weights
  const tensors = await client.tensors(id)
  assertEquals(tensors.files.length, 1)
  assertEquals(tensors.files[0].format, 'safetensors')
  assertEquals(tensors.files[0].precision, 'bf16')
  assertEquals(tensors.files[0].metadata['modelspec.title'], 'Tiny')
  assertEquals(tensors.files[0].tensors, [{ name: 'layers.0.weight', dtype: 'BF16', shape: [2, 2] }, { name: 'layers.1.bias', dtype: 'BF16', shape: [2] }])
  const missing = await fetch(`${url}/api/models/nope/tensors`, { headers: { authorization: `Bearer ${token}` } })
  assertEquals(missing.status, 404)

  // the variant recipes
  const { variants } = await client.variants()
  const convrot = variants.find((item) => item.id === 'int8-convrot')
  assert(convrot, 'int8-convrot is listed')
  assert(convrot.suffix.length > 0 && convrot.label.length > 0)
  assert(convrot.families.some((entry) => entry.family === 'krea2' && entry.kinds.length > 0 && entry.layers.length > 0))
}))
