import { lstat, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { createClient } from '../../client/mod.ts'
import { safetensorsHeader } from '../../formats/mod.ts'
import type { Job } from '../../core/src/types.ts'
import { until, withServer } from './helpers.ts'

/** `POST /api/models/local` (client `registerLocal`): a forged LoRA in `<home>/inbox/forge/` becomes a record through a register job. */

function tinyLora(seed: number): Uint8Array {
  const names = ['diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight', 'diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight']
  const header = safetensorsHeader(names.map((name) => ({ name, dtype: 'F16', shape: [2, 2], byteLength: 8 })), { format: 'pt' })
  return new Uint8Array([...header, ...new Uint8Array(16).fill(seed)])
}

test('the server creates inbox/forge on start and registers a forged LoRA through a register job', () => withServer(async ({ url, token, home }) => {
  assert((await stat(join(home, 'inbox', 'forge'))).isDirectory())
  const client = createClient({ baseUrl: url, token })
  const finished = (id: string) => until(async () => {
    const job = await client.job(id)
    return job.state === 'done' || job.state === 'failed' ? job : null
  })
  const body = {
    file: 'forge/hands.safetensors', name: 'Good Hands', family: 'qwen-image-2.1', triggerWords: ['g00dhands'], tags: ['hands'],
    parents: [{ sha256: 'c'.repeat(64), name: 'Some LoRA', strength: 0.7, components: 'all' }], recipe: { rank: 4 },
  }

  // refused up front
  for (const bad of [{ ...body, file: '' }, { ...body, kind: 'checkpoint' }, { ...body, name: ' ' }, { ...body, family: 'nope' }, { ...body, parents: undefined }]) {
    const response = await fetch(`${url}/api/models/local`, { method: 'POST', headers: { authorization: `Bearer ${token}`, 'content-type': 'application/json' }, body: JSON.stringify(bad) })
    assertEquals(response.status, 400, JSON.stringify(bad))
  }

  // a file that is not in the inbox: the job fails and says so
  const missing = await client.registerLocal(body)
  assertEquals(missing.job.type, 'register')
  const failed = await finished(missing.job.id)
  assertEquals(failed.state, 'failed')
  assert(failed.error?.includes('not in the inbox'), failed.error)

  // the file waits in the inbox: the job registers it
  await writeFile(join(home, 'inbox', 'forge', 'hands.safetensors'), tinyLora(9))
  const started = await client.registerLocal(body)
  const done: Job = await finished(started.job.id)
  assertEquals(done.state, 'done', done.error)
  assertEquals(done.modelIds.length, 1)
  const view = await client.model(done.modelIds[0])
  assertEquals(view.record.source.type, 'local')
  assertEquals(view.record.origin.via, 'forge')
  assertEquals(view.record.triggerWords, ['g00dhands'])
  assertEquals(view.record.links[0].folder, 'loras')
  assert((await client.cardText(done.modelIds[0])).includes('## Lineage'))
  await lstat(join(home, 'inbox', 'forge', 'hands.safetensors')).then(() => assert(false, 'the file stays in the inbox'), () => {})

  // the same weights again are refused
  await writeFile(join(home, 'inbox', 'forge', 'again.safetensors'), tinyLora(9))
  const again = await finished((await client.registerLocal({ ...body, file: 'forge/again.safetensors', name: 'Again' })).job.id)
  assertEquals(again.state, 'failed')
  assert(again.error?.includes('already in the library'), again.error)

  // a record made here has no remote: resync-all leaves it out
  const resync = await client.resyncAll()
  assertEquals(resync.params.ids, [])
}))
