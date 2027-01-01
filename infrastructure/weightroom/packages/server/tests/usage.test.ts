import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { makeRecord, seedRecord } from '../../library/tests/fixtures.ts'
import type { StorageReport, UsageResponse } from '../src/contract.ts'
import { openUsage, recordsLoaded } from '../src/usage.ts'
import { withServer } from './helpers.ts'

/** `POST /api/usage`: the file names a host's workflows loaded stamp the records they are, and a converted copy stamps its source. */

const link = (folder: string, name: string) => ({ view: 'comfyui' as const, folder, name })
const origin = { via: 'download' as const, at: '2026-01-01T00:00:00.000Z' }

test('recordsLoaded: a name is a link name or the end of folder/name at a path boundary; a copy brings its source', () => {
  const records = [
    { id: 'flux', links: [link('checkpoints', 'flux1-dev.safetensors')], origin },
    { id: 'lora', links: [link('loras/qwen', 'x.safetensors')], origin },
    { id: 'ill', links: [link('checkpoints/illustrious', 'foo.safetensors')], origin },
    { id: 'copy', links: [link('diffusion_models/qwen', 'q.int8.safetensors')], origin: { via: 'convert' as const, at: '', from: 'src', recipe: 'int8-convrot' } },
    { id: 'src', links: [], origin },
    { id: 'llm', links: [{ view: 'llm' as const, folder: 'gguf', name: 'flux1-dev.safetensors' }], origin },
  ]
  const loaded = (...names: string[]) => recordsLoaded(records, names).sort()
  assertEquals(loaded('flux1-dev.safetensors'), ['flux'])
  assertEquals(loaded('loras/qwen/x.safetensors'), ['lora'])
  assertEquals(loaded('x.safetensors'), ['lora'])
  assertEquals(loaded('illustrious/foo.safetensors'), ['ill'])
  assertEquals(loaded('checkpoints\\illustrious\\foo.safetensors'), ['ill'])
  assertEquals(loaded('oo.safetensors', 'trious/foo.safetensors', 'nope.safetensors'), [], 'only whole path parts match')
  assertEquals(loaded('qwen/q.int8.safetensors'), ['copy', 'src'])
})

test('usage keeps when tracking began: set once, and for an older store its oldest stamp', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'weightroom-usage-'))
  try {
    const path = join(dir, 'usage.sqlite')
    const first = openUsage(path)
    const began = first.since()
    first.touch(['a'], '2026-12-01T00:00:00.000Z')
    first.close()
    const again = openUsage(path)
    assertEquals(again.since(), began)
    again.close()
    const old = join(dir, 'old.sqlite')
    const db = openUsage(old)
    db.close()
    const { DatabaseSync } = await import('node:sqlite')
    const raw = new DatabaseSync(old)
    raw.exec('drop table meta')
    raw.exec("insert into usage values ('x', '2026-11-19T08:00:00.000Z'), ('y', '2026-11-20T08:00:00.000Z')")
    raw.close()
    const upgraded = openUsage(old)
    assertEquals(upgraded.since(), '2026-11-19T08:00:00.000Z')
    upgraded.close()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('POST /api/usage stamps the records a workflow loaded, ignores unknown names, bounds the list, and the report says when tracking began', () => withServer(async ({ url, token, home }) => {
  const headers = { authorization: `Bearer ${token}`, 'content-type': 'application/json' }
  const send = async (body: unknown) => await fetch(`${url}/api/usage`, { method: 'POST', headers, body: JSON.stringify(body) })
  const report = async () => await (await fetch(`${url}/api/storage?refresh=1`, { headers })).json() as StorageReport
  const lora = '01JLORA00000000000000000AA'
  const src = '01JSRC000000000000000000BB'
  const copy = '01JCOPY00000000000000000CC'
  await seedRecord(home, makeRecord({ id: lora, links: [link('loras/qwen', 'x.safetensors')] }))
  await seedRecord(home, makeRecord({ id: src, links: [] }))
  await seedRecord(home, makeRecord({ id: copy, links: [link('diffusion_models/qwen', 'q.int8.safetensors')], origin: { via: 'convert', at: '2026-01-01T00:00:00.000Z', from: src, recipe: 'int8-convrot' } }))

  const before = await report()
  assert(before.usageSince && !Number.isNaN(Date.parse(before.usageSince)))
  assertEquals(before.records.every((record) => record.lastAskedAt === null), true)

  const answer = await send({ names: ['loras/qwen/x.safetensors', 'qwen/q.int8.safetensors', 'unknown.safetensors'] })
  assertEquals(answer.status, 200)
  assertEquals(await answer.json() as UsageResponse, { matched: 3 })
  const after = await report()
  assertEquals(after.records.filter((record) => record.lastAskedAt).map((record) => record.id).sort(), [copy, lora, src])
  assertEquals((await (await send({ names: ['nothing.safetensors'] })).json() as UsageResponse).matched, 0)

  assertEquals((await send({ names: 'x' })).status, 400)
  assertEquals((await send({ names: Array(201).fill('a.safetensors') })).status, 400)
  assertEquals((await send({ names: ['a'.repeat(301)] })).status, 400)
  assertEquals((await send({ names: [''] })).status, 400)
}))
