import { test } from 'bun:test'
import { decodePng, encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { workingSource } from '../../src/plugins/image-edit/server/working-source.ts'

/** What a run is sent of a picture (src/plugins/image-edit/server/working-source.ts): never more than it works with. */

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** A noisy opaque picture, so its PNG does not compress away. */
function photo(width: number, height: number): Uint8Array {
  const data = new Uint8Array(width * height * 3)
  for (let i = 0; i < data.length; i++) data[i] = (i * 2654435761 >>> 24) & 0xff
  return encodePng({ width, height, channels: 3, data })
}

const isJpeg = (bytes: Uint8Array) => bytes[0] === 0xff && bytes[1] === 0xd8

test('a picture larger than the run works at is scaled down to still cover it, and an opaque one goes as a JPEG', async () => {
  const sent = await workingSource(photo(800, 600), { width: 200, height: 100 }, 'source')
  assert(sent.name === 'source.jpg' && isJpeg(sent.bytes), sent.name)
  // covering 200x100 from 800x600 takes a quarter: 200x150
  const sof = sent.bytes.findIndex((value, index) => value === 0xff && sent.bytes[index + 1] === 0xc0)
  const height = (sent.bytes[sof + 5] << 8) | sent.bytes[sof + 6], width = (sent.bytes[sof + 7] << 8) | sent.bytes[sof + 8]
  assert(width === 200 && height === 150, `${width}x${height}`)
})

test('a small picture the run needs whole goes unchanged; one with transparency stays a PNG', async () => {
  const small = photo(64, 48)
  const same = await workingSource(small, { width: 128, height: 96 }, 'small')
  assert(same.name === 'small.png' && same.bytes === small, 'no scaling, lossless and untouched')
  const rgba = new Uint8Array(100 * 100 * 4).fill(200)
  rgba[3] = 0
  const clear = await workingSource(encodePng({ width: 100, height: 100, channels: 4, data: rgba }), { width: 50, height: 50 }, 'logo')
  assert(clear.name === 'logo.png' && decodePng(clear.bytes)?.width === 50 && decodePng(clear.bytes)?.channels === 4)
})
