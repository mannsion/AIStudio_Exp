import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { openLibrary } from '../mod.ts'
import { makeRecord, seedRecord } from './fixtures.ts'

test('index rebuild (missing index.sqlite) reproduces the same list output', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  for (let i = 0; i < 5; i++) {
    await seedRecord(
      home,
      makeRecord({
        id: `01F0000000000000000000000${i}`,
        name: `Model ${i}`,
        tags: i % 2 === 0 ? ['even'] : ['odd'],
        classification: {
          kind: i % 2 === 0 ? 'lora' : 'checkpoint',
          family: 'illustrious',
          format: 'safetensors',
          precision: null,
          confidence: 0.7,
          claims: [],
          conflicts: [],
        },
      }),
    )
  }

  const library1 = await openLibrary(home, { create: true })
  const before = await library1.list({ sort: 'name' })
  assertEquals(before.total, 5)

  await rm(`${home}/index.sqlite`, { force: true })

  const library2 = await openLibrary(home)
  const after = await library2.list({ sort: 'name' })
  assertEquals(after.total, before.total)
  assertEquals(after.items.map((i) => i.id), before.items.map((i) => i.id))
  assertEquals(after.facets, before.facets)
})
