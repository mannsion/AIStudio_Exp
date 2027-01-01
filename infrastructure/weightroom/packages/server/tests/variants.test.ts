import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { safetensorsHeader } from '../../formats/mod.ts'
import { makeRecord, seedRecord, seedStoreFile } from '../../library/tests/fixtures.ts'
import type { Job } from '../../core/src/types.ts'
import type { VariantResponse } from '../src/contract.ts'
import { until, withServer } from './helpers.ts'

/** `POST /api/models/:id/variants`: why a model cannot be converted, the convert job (one at a time), then the copy itself. */

function tinyQwen(): Uint8Array {
  const weight = new Uint8Array(4 * 256 * 2)
  const header = safetensorsHeader([{ name: 'transformer_blocks.0.attn.to_q.weight', dtype: 'BF16', shape: [4, 256], byteLength: weight.length }], { format: 'pt' })
  return new Uint8Array([...header, ...weight])
}

test('the API converts an installed model once, reports the job while it runs, then the copy; another family is refused with why', () => withServer(async ({ url, token, home }) => {
  const id = '01JQWEN000000000000000000A'
  const bytes = tinyQwen()
  const path = `store/${id}/custom.safetensors`
  await seedStoreFile(home, path, bytes)
  await seedRecord(home, makeRecord({
    id, name: 'Custom Qwen', files: [{ path, name: 'custom.safetensors', size: bytes.length, sha256: null, role: 'model', format: 'safetensors' }],
    classification: { kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
    links: [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-image/custom.safetensors' }],
  }))
  const sdxl = '01JSDXL000000000000000000B'
  await seedStoreFile(home, `store/${sdxl}/model.safetensors`, bytes)
  await seedRecord(home, makeRecord({ id: sdxl, classification: { kind: 'checkpoint', family: 'sdxl', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] } }))

  const ask = async (model: string, recipe = 'int8-convrot') => {
    const response = await fetch(`${url}/api/models/${model}/variants`, { method: 'POST', headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify({ recipe }) })
    return { status: response.status, body: await response.json() as VariantResponse }
  }
  const refused = await ask(sdxl)
  assert(refused.body.state === 'unsupported' && refused.body.reason.includes('no layer map'), JSON.stringify(refused.body))
  assertEquals((await ask(id, 'nope')).status, 400)

  const started = await ask(id)
  assert(started.status === 201 && started.body.state === 'converting' && started.body.format === 'INT8 ConvRot', JSON.stringify(started.body))
  const jobId = (started.body as { job: Job }).job.id
  await until(async () => {
    const response = await fetch(`${url}/api/jobs/${jobId}`, { headers: { authorization: `Bearer ${token}` } })
    const job = await response.json() as Job
    if (job.state === 'failed') throw new Error(job.error)
    return job.state === 'done' ? job : null
  })
  const made = await ask(id)
  assert(made.status === 200 && made.body.state === 'present', JSON.stringify(made.body))
  const copyId = (made.body as { record: { id: string } }).record.id
  const asked = await (await fetch(`${url}/api/storage?refresh=1`, { headers: { authorization: `Bearer ${token}` } })).json() as { records: { id: string; lastAskedAt: string | null }[] }
  for (const stamped of [copyId, id]) assert(asked.records.find((item) => item.id === stamped)?.lastAskedAt, `${stamped} was asked for`)
  assertEquals((made.body as { record: { links: unknown } }).record.links, [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-image/custom.int8-convrot.safetensors' }])
}))

test('a failed conversion is not started again on every request: removing its job from the list tries again', () => withServer(async ({ url, token, home }) => {
  const id = '01JQWEN000000000000000000C'
  // the weight's data is cut short: the header reads, the conversion fails
  const bytes = tinyQwen().slice(0, -1048)
  const path = `store/${id}/broken.safetensors`
  await seedStoreFile(home, path, bytes)
  await seedRecord(home, makeRecord({
    id, name: 'Broken Qwen', files: [{ path, name: 'broken.safetensors', size: bytes.length, sha256: null, role: 'model', format: 'safetensors' }],
    classification: { kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
    links: [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-image/broken.safetensors' }],
  }))
  const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
  const ask = async () => {
    const response = await fetch(`${url}/api/models/${id}/variants`, { method: 'POST', headers, body: JSON.stringify({ recipe: 'int8-convrot' }) })
    return { status: response.status, body: await response.json() as VariantResponse }
  }
  const failed = (jobId: string) => until(async () => {
    const job = await (await fetch(`${url}/api/jobs/${jobId}`, { headers })).json() as Job
    if (job.state === 'done') throw new Error('the conversion should fail')
    return job.state === 'failed' ? job : null
  })
  const started = await ask()
  assert(started.status === 201 && started.body.state === 'converting', JSON.stringify(started.body))
  const jobId = (started.body as { job: Job }).job.id
  await failed(jobId)
  const again = await ask()
  assert(again.status === 200 && again.body.state === 'unsupported' && again.body.reason.startsWith('Its conversion failed'), JSON.stringify(again.body))
  assertEquals((await fetch(`${url}/api/jobs/${jobId}`, { method: 'DELETE', headers })).status, 200)
  const retried = await ask()
  assert(retried.status === 201 && retried.body.state === 'converting', JSON.stringify(retried.body))
  await failed((retried.body as { job: Job }).job.id)
}))
