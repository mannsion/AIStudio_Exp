import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { createHash } from 'node:crypto'
import { hashFile } from '../mod.ts'

function pseudoRandomBytes(size: number, seed = 7): Uint8Array {
  const buf = new Uint8Array(size)
  let x = seed
  for (let i = 0; i < size; i++) {
    x = (x * 1103515245 + 12345) & 0x7fffffff
    buf[i] = x & 0xff
  }
  return buf
}

test('hashFile computes streaming sha256 matching node:crypto', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const path = `${dir}/payload.bin`
  const data = pseudoRandomBytes(5 * 1024 * 1024 + 37)
  await writeFile(path, data)
  const expected = createHash('sha256').update(data).digest('hex')
  const got = await hashFile(path)
  assertEquals(got, expected)
})

test('hashFile reports progress and respects an abort signal', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const path = `${dir}/payload.bin`
  const data = pseudoRandomBytes(2 * 1024 * 1024)
  await writeFile(path, data)

  const seen: number[] = []
  await hashFile(path, { onProgress: (done) => seen.push(done) })
  assertEquals(seen[seen.length - 1], data.length)

  const controller = new AbortController()
  controller.abort(new Error('stop'))
  await assertRejects(() => hashFile(path, { signal: controller.signal }))
})
