import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import type { LearnDeps, ModelProfile } from '../../core/mod.ts'
import { openLibrary } from '../mod.ts'
import { makeRecord, seedRecord } from './fixtures.ts'

const profile = { schema: 1, model: 'stub', at: new Date().toISOString(), inputs: 'x', summary: 'A test model.' } as ModelProfile
const config = { baseUrl: 'http://stub.invalid', model: 'stub', apiKey: 'stub' }

function deps(calls: { n: number }, results: ({ profile: ModelProfile | null; error?: string; transient?: boolean })[]): LearnDeps {
  return { config, backoffMs: [0, 0], learnModel: () => Promise.resolve(results[Math.min(calls.n++, results.length - 1)]) }
}

test('learn: stores the profile and marks done; a fresh profile is skipped unless forced', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000A' }))
    const library = await openLibrary(home, { create: true })
    const calls = { n: 0 }
    const assistant = deps(calls, [{ profile }])
    const signal = new AbortController().signal
    const done = await library.learn('01JLEARN0000000000000000A', { assistant, signal })
    assertEquals([done.learning?.state, done.profile?.summary, calls.n], ['done', 'A test model.', 1])
    await library.learn('01JLEARN0000000000000000A', { assistant, signal })
    assertEquals(calls.n, 1)
    await library.learn('01JLEARN0000000000000000A', { assistant, signal, force: true })
    assertEquals(calls.n, 2)
    assertEquals(await library.needsLearning(), [])
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('learn: three failed attempts end as failed, and the record is listed for another try', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000B' }))
    const library = await openLibrary(home, { create: true })
    const calls = { n: 0 }
    const failed = await library.learn('01JLEARN0000000000000000B', { assistant: deps(calls, [{ profile: null, error: 'boom' }]), signal: new AbortController().signal })
    assertEquals([failed.learning?.state, failed.learning?.attempts, failed.learning?.error, calls.n], ['failed', 3, 'boom', 3])
    assertEquals(await library.needsLearning(), ['01JLEARN0000000000000000B'])
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('learn: a permanent failure stops at once, is kept out of the backfill and is listed again for an explicit re-learn', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000C' }))
    const library = await openLibrary(home, { create: true })
    const calls = { n: 0 }
    const failed = await library.learn('01JLEARN0000000000000000C', {
      assistant: deps(calls, [{ profile: null, error: 'HTTP 400: request exceeds the context window', transient: false }]), signal: new AbortController().signal,
    })
    assertEquals([failed.learning?.state, failed.learning?.permanent, failed.learning?.attempts, calls.n], ['failed', true, 1, 1])
    assertEquals(await library.needsLearning({ skipPermanent: true }), [])
    assertEquals(await library.needsLearning(), ['01JLEARN0000000000000000C'])
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('learn: a transient failure retries up to limits.attempts, then ends as failed but stays in the backfill', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000D' }))
    const library = await openLibrary(home, { create: true })
    const calls = { n: 0 }
    const assistant = { ...deps(calls, [{ profile: null, error: 'timeout', transient: true }]), limits: { contextTokens: 32768, answerTokens: 4096, timeoutMs: 1000, attempts: 2, backoffMs: [0], concurrency: 1 } }
    const failed = await library.learn('01JLEARN0000000000000000D', { assistant, signal: new AbortController().signal })
    assertEquals([failed.learning?.state, failed.learning?.permanent, calls.n], ['failed', undefined, 2])
    assertEquals(await library.needsLearning({ skipPermanent: true }), ['01JLEARN0000000000000000D'])
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('learn: an interruption (pause, shutdown) returns the record to pending and rethrows; it is not a failure and is learned on the next run', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000E' }))
    const library = await openLibrary(home, { create: true })
    const controller = new AbortController()
    const reason = new Error('Paused.')
    const assistant: LearnDeps = {
      config, backoffMs: [0],
      // the model call is cut short by the pause and reports the abort as a plain error, as a fetch would
      learnModel: () => {
        controller.abort(reason)
        return Promise.resolve({ profile: null, error: 'Paused.' })
      },
    }
    let thrown: unknown
    try {
      await library.learn('01JLEARN0000000000000000E', { assistant, signal: controller.signal })
    } catch (error) {
      thrown = error
    }
    assertEquals(thrown, reason)
    const record = await library.get('01JLEARN0000000000000000E')
    assertEquals([record?.learning?.state, record?.learning?.error], ['pending', undefined])
    assertEquals(await library.needsLearning({ skipPermanent: true }), ['01JLEARN0000000000000000E'])
    const calls = { n: 0 }
    const resumed = await library.learn('01JLEARN0000000000000000E', { assistant: deps(calls, [{ profile }]), signal: new AbortController().signal })
    assertEquals(resumed.learning?.state, 'done')
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})

test('needsLearning: never-tried and interrupted records are selected, finished ones only with all', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  try {
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000F' }))
    await seedRecord(home, makeRecord({ id: '01JLEARN0000000000000000G', learning: { state: 'pending', attempts: 0, at: new Date().toISOString(), error: 'Paused.' } }))
    const library = await openLibrary(home, { create: true })
    await library.learn('01JLEARN0000000000000000F', { assistant: deps({ n: 0 }, [{ profile }]), signal: new AbortController().signal })
    assertEquals(await library.needsLearning({ skipPermanent: true }), ['01JLEARN0000000000000000G'])
    assertEquals((await library.needsLearning({ all: true })).sort(), ['01JLEARN0000000000000000F', '01JLEARN0000000000000000G'])
  } finally {
    await rm(home, { recursive: true, force: true })
  }
})
