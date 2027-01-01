import { test } from 'bun:test'
import { ago, clock, compactNumber, dateTime, duration, errorMessage, plural } from '../../src/lib/format.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: unknown, expected: unknown) {
  assert(actual === expected, `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

test('errorMessage reads an Error, a string, else a sentence', () => {
  same(errorMessage(new Error('boom')), 'boom')
  same(errorMessage('plain'), 'plain')
  same(errorMessage({}), 'Something went wrong.')
  same(errorMessage(new Error('')), 'Something went wrong.')
})

test('plural counts and takes an irregular plural', () => {
  same(plural(1, 'picture'), '1 picture')
  same(plural(0, 'picture'), '0 pictures')
  same(plural(3, 'picture'), '3 pictures')
  same(plural(2, 'person', 'people'), '2 people')
  same(plural(1, 'person', 'people'), '1 person')
})

test('duration is one style', () => {
  same(duration(45_000), '45s')
  same(duration(0), '0s')
  same(duration(65_000), '1m 05s')
  same(duration(3_720_000), '1h 02m')
  same(duration(-5), '0s')
})

test('clock is a media timecode', () => {
  same(clock(65), '1:05')
  same(clock(5), '0:05')
  same(clock(65.25, { ms: true }), '1:05.250')
  same(clock(3725), '1:02:05')
})

test('ago steps from just now to a date', () => {
  const now = Date.UTC(2026, 9, 15, 12)
  same(ago(now - 10_000, now), 'just now')
  same(ago(now - 5 * 60_000, now), '5 min ago')
  same(ago(now - 3 * 3600_000, now), '3 h ago')
  same(ago(now - 30 * 3600_000, now), 'yesterday')
  same(ago(now - 5 * 86400_000, now), new Date(now - 5 * 86400_000).toLocaleDateString())
})

test('dateTime gives a readable stamp', () => {
  assert(dateTime(Date.UTC(2026, 9, 15, 12)).length > 6)
})

test('clock can show tenths', () => {
  same(clock(65.25, { tenths: true }), '1:05.2')
  same(clock(5, { tenths: true }), '0:05.0')
})

test('compactNumber shortens counts', () => {
  same(compactNumber(950), '950')
  same(compactNumber(1234), '1.2k')
  same(compactNumber(12_400), '12k')
  same(compactNumber(999_600), '1M')
  same(compactNumber(3_000_000), '3M')
  same(compactNumber(1_500_000_000), '1.5B')
  same(compactNumber(-2500), '-2.5k')
})
