import { test } from 'bun:test'
import { sha256Hex } from '../../src/lib/sha256.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const text = (value: string) => new TextEncoder().encode(value)

test('the JavaScript fallback gives the same hex digest as crypto.subtle', async () => {
  const abc = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
  assert(await sha256Hex(text('abc')) === abc && await sha256Hex(text('abc'), null) === abc)
  assert(await sha256Hex(text('xabcx').subarray(1, 4), null) === abc)
  assert(await sha256Hex(new ArrayBuffer(0), null) === 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')
  const large = Uint8Array.from({ length: (9 << 20) + 3 }, (_, index) => (index * 31 + 7) & 255)
  assert(await sha256Hex(large.buffer, null) === await sha256Hex(large.buffer), 'chunked fallback matches crypto.subtle')
})
