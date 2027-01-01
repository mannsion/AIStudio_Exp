import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import type { Job } from '../../core/src/types.ts'
import { jobPhase, jobProgressText, statusLabel } from '../src/lib/status.ts'

function job(state: Job['state'], progress: Partial<Job['progress']> = {}): Job {
  return {
    id: 'j', type: 'download', state, title: 'x', params: {}, modelIds: [], createdAt: '2026-01-01T00:00:00Z',
    progress: { stage: 'downloading', bytesDone: 42, bytesTotal: 100, filesDone: 0, filesTotal: 1, speed: 38 * 1024 * 1024, eta: 72, ...progress },
  }
}

test('one vocabulary: a running download reads "Downloading 42% · 38.0 MB/s · 1m 12s"', () => {
  const running = job('running')
  assertEquals(jobPhase(running), 'Downloading')
  assertEquals(jobProgressText(running), '42% · 38.0 MB/s · 1m 12s')
  assertEquals(statusLabel({ state: 'downloading', job: running }), 'Downloading 42%')
  assertEquals(statusLabel({ state: 'downloading', job: job('running', { stage: 'verifying', bytesTotal: null }) }), 'Verifying')
})

test('one vocabulary: queued, paused, failed and installed', () => {
  assertEquals(statusLabel({ state: 'queued', job: job('queued', { stage: 'queued', bytesDone: 0 }) }), 'Queued')
  assertEquals(statusLabel({ state: 'paused', job: job('paused') }), 'Paused 42%')
  assertEquals(jobProgressText(job('paused')), '42%', 'no speed or time left while paused')
  assertEquals(statusLabel({ state: 'failed', job: job('failed') }), 'Failed')
  assertEquals(statusLabel({ state: 'installed', modelIds: ['r'] }), 'Installed')
})
