import { test } from 'bun:test'
import { assertEquals, assertStrictEquals } from '@weightroom/core/test-assert'
import { QueryClient } from '@tanstack/react-query'
import type { Job } from '../../client/mod.ts'
import { cacheJob, jobMatches, withJob } from '../src/job-cache.ts'
import { weightroomKeys } from '../src/keys.ts'

function job(id: string, state: Job['state'], type: Job['type'] = 'download'): Job {
  return {
    id, type, state, title: id, params: {}, modelIds: [], createdAt: '2026-01-01T00:00:00Z',
    progress: { stage: 'queued', bytesDone: 0, bytesTotal: null, filesDone: 0, filesTotal: null, speed: 0, eta: null },
  }
}

test('withJob: replaces in place, adds new jobs on top, drops ones that no longer match the filter', () => {
  const a = job('a', 'running')
  const b = job('b', 'queued')
  assertEquals(withJob([a, b], { ...a, state: 'paused' }, undefined).map((item) => item.state), ['paused', 'queued'])
  assertEquals(withJob([a], b, undefined).map((item) => item.id), ['b', 'a'])
  assertEquals(withJob([a, b], { ...a, state: 'done' }, { state: ['running', 'queued'] }).map((item) => item.id), ['b'])
  const list = [a]
  assertStrictEquals(withJob(list, job('v', 'running', 'verify'), { type: 'download' }), list, 'untouched when it never belonged')
  assertEquals(jobMatches(b, { state: ['queued'], type: 'download' }), true)
})

test('cacheJob: the stream always wins; a late mutation answer only fills in a job not seen yet', () => {
  const queryClient = new QueryClient()
  queryClient.setQueryData(weightroomKeys.jobs(), [] as Job[])
  queryClient.setQueryData(weightroomKeys.jobs({ state: ['failed'] }), [] as Job[])
  cacheJob(queryClient, job('a', 'queued'), { known: 'keep' })
  assertEquals(queryClient.getQueryData<Job[]>(weightroomKeys.jobs())?.map((item) => item.state), ['queued'], 'a new download shows at once')
  cacheJob(queryClient, job('a', 'paused'))
  cacheJob(queryClient, job('a', 'running'), { known: 'keep' })
  assertEquals(queryClient.getQueryData<Job>(weightroomKeys.job('a'))?.state, 'paused', 'a late answer does not roll it back')
  assertEquals(queryClient.getQueryData<Job[]>(weightroomKeys.jobs({ state: ['failed'] })), [])
  cacheJob(queryClient, job('a', 'failed'))
  assertEquals(queryClient.getQueryData<Job[]>(weightroomKeys.jobs({ state: ['failed'] }))?.length, 1)
  queryClient.clear()
})
