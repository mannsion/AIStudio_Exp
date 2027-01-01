import { test } from 'bun:test'
import { assertEquals, assertNotEquals } from '@weightroom/core/test-assert'
import { hueFor, swatchStyle } from '../src/lib/hash.ts'

test('hueFor is deterministic and bounded to 0..359', () => {
  const first = hueFor('illustrious')
  const second = hueFor('illustrious')
  assertEquals(first, second)
  assertEquals(first >= 0 && first < 360, true)
})

test('hueFor distinguishes different family ids (no collisions for this fixture set)', () => {
  const ids = ['sdxl', 'illustrious', 'noobai', 'pony', 'qwen-image', 'qwen-image-2.1', 'qwen3.8-flash-next']
  const hues = new Set(ids.map(hueFor))
  assertEquals(hues.size, ids.length)
})

test('swatchStyle derives background/color/borderColor from the same hue', () => {
  const style = swatchStyle('illustrious')
  const hue = hueFor('illustrious')
  assertEquals(style.color, `hsl(${hue} 55% 36%)`)
  assertNotEquals(style.background, style.color)
})
