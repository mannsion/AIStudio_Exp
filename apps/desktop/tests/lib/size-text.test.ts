import { test } from 'bun:test'
import { areaOf, megapixels, parseSizeText, sizeText, snapSide } from '../../src/lib/image-inference/size-text.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: unknown, expected: unknown) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

test('parseSizeText reads sizes, aspects and nothing else', () => {
  same(parseSizeText('2688x1536'), { kind: 'size', width: 2688, height: 1536 })
  same(parseSizeText(' 512 × 768 '), { kind: 'size', width: 512, height: 768 })
  same(parseSizeText('16:9'), { kind: 'aspect', width: 16, height: 9 })
  same(parseSizeText('0:9'), null)
  same(parseSizeText('auto'), null)
  same(parseSizeText(null), null)
})

test('sizeText writes what parseSizeText reads', () => {
  same(sizeText({ width: 64, height: 32 }), '64x32')
  same(sizeText(null), null)
})

test('snapSide snaps to the multiple within the bounds', () => {
  same(snapSide(1000, 64), 1024)
  same(snapSide(1, 16), 16)
  same(snapSide(5000, 16, 16, 4096), 4096)
  same(snapSide(100, 64, 256), 256)
  same(snapSide(NaN, 8), 8)
})

test('areaOf and megapixels', () => {
  same(areaOf({ width: 1000, height: 2000 }), 2_000_000)
  same(megapixels({ width: 2688, height: 1536 }), '4.1 MP')
})
