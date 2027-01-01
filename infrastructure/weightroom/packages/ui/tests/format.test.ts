import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { formatBytes, formatCompactNumber, formatEta, formatPercent, formatSpeed } from '../src/lib/format.ts'

test('formatBytes scales to the right unit', () => {
  assertEquals(formatBytes(0), '0 B')
  assertEquals(formatBytes(512), '512 B')
  assertEquals(formatBytes(228_519_424), '217.9 MB')
  assertEquals(formatBytes(6_938_040_320), '6.5 GB')
  assertEquals(formatBytes(null), '—')
  assertEquals(formatBytes(undefined), '—')
})

test('formatSpeed appends /s, and is a dash at zero', () => {
  assertEquals(formatSpeed(1_048_576), '1.0 MB/s')
  assertEquals(formatSpeed(0), '—')
  assertEquals(formatSpeed(null), '—')
})

test('formatEta renders hours/minutes/seconds and the done/unknown edges', () => {
  assertEquals(formatEta(5), '5s')
  assertEquals(formatEta(90), '1m 30s')
  assertEquals(formatEta(3725), '1h 2m')
  assertEquals(formatEta(0), 'done')
  assertEquals(formatEta(null), '—')
})

test('formatPercent clamps into 0..100 and treats a null/zero total as 0', () => {
  assertEquals(formatPercent(50, 100), 50)
  assertEquals(formatPercent(150, 100), 100)
  assertEquals(formatPercent(10, null), 0)
  assertEquals(formatPercent(10, 0), 0)
})

test('formatCompactNumber abbreviates large counts', () => {
  assertEquals(formatCompactNumber(48213), '48.2K')
  assertEquals(formatCompactNumber(null), '—')
})
