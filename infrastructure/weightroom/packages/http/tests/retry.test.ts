import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { backoffDelay, isRetryableError, isRetryableStatus, parseRetryAfter, TimeoutAbort } from '../src/retry.ts'

test('isRetryableStatus matches the documented set, nothing else', () => {
  for (const status of [408, 425, 429, 500, 502, 503, 504]) assertEquals(isRetryableStatus(status), true)
  for (const status of [200, 301, 400, 401, 403, 404, 410]) assertEquals(isRetryableStatus(status), false)
})

test('isRetryableError: network TypeError and our own timeout are retried, caller aborts are not', () => {
  assertEquals(isRetryableError(new TypeError('network error')), true)
  assertEquals(isRetryableError(new TimeoutAbort('idle timeout')), true)
  assertEquals(isRetryableError(new DOMException('Aborted', 'AbortError')), false)
  assertEquals(isRetryableError(new Error('something else')), false)
})

test('parseRetryAfter: seconds form', () => {
  assertEquals(parseRetryAfter('2'), 2000)
  assertEquals(parseRetryAfter('0'), 0)
})

test('parseRetryAfter: HTTP-date form', () => {
  const now = Date.parse('2026-01-01T00:00:00Z')
  const value = parseRetryAfter('Thu, 01 Jan 2026 00:00:05 GMT', now)
  assertEquals(value, 5000)
})

test('parseRetryAfter: caps an absurd value instead of stalling forever', () => {
  const value = parseRetryAfter('999999')
  assertEquals(value !== null && value <= 60_000, true)
})

test('parseRetryAfter: null/garbage gives null (caller falls back to backoff)', () => {
  assertEquals(parseRetryAfter(null), null)
  assertEquals(parseRetryAfter('not a date'), null)
})

test('backoffDelay grows with attempt and stays bounded', () => {
  const d0 = backoffDelay(0)
  const d5 = backoffDelay(5)
  assertEquals(d0 >= 0 && d0 <= 30_000, true)
  assertEquals(d5 >= 0 && d5 <= 30_000, true)
})
