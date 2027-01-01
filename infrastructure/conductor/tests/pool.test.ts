import { test } from 'bun:test'
import { createComfyPool, type PoolWorker } from '../server/jobs/pool.ts'
import { assertEquals } from './test-helpers.ts'

/**
 * The ComfyUI pool's rule: video only on the video worker and ahead of every waiting job; any other job
 * on whichever worker is free when it gets one, the video worker first while no video waits; nothing running is moved.
 */

const VIDEO: PoolWorker = { id: 'comfyui-video', url: 'http://video', up: true }
const OTHER: PoolWorker = { id: 'comfyui', url: 'http://other', up: true }

/** A pool whose starts are recorded as `id@worker` (with `!` when the card is freed first). */
function recorded(workers: PoolWorker[]) {
  const pool = createComfyPool()
  pool.update(workers)
  const starts: string[] = []
  const submit = (id: string, kind: 'comfyui' | 'comfyui-video', pin?: PoolWorker['id']) => pool.enqueue(id, kind, (worker, clear) => { starts.push(`${id}@${worker.id}${clear ? '!' : ''}`) }, pin)
  return { pool, starts, submit }
}

test('pool: a job both workers could take goes to the video worker, the next to the other', () => {
  const { starts, submit } = recorded([OTHER, VIDEO])
  submit('a', 'comfyui')
  submit('b', 'comfyui')
  submit('c', 'comfyui')
  assertEquals(starts, ['a@comfyui-video', 'b@comfyui'])
})

test('pool: a video waits for the job on the video worker, then goes ahead of waiting pictures; pictures move to the other worker', () => {
  const { pool, starts, submit } = recorded([VIDEO, OTHER])
  submit('p1', 'comfyui')
  submit('p2', 'comfyui')
  submit('v', 'comfyui-video')
  submit('p3', 'comfyui')
  submit('p4', 'comfyui')
  assertEquals(starts, ['p1@comfyui-video', 'p2@comfyui'])
  pool.finished('comfyui', 'p2')
  assertEquals(starts.at(-1), 'p3@comfyui', 'a waiting video keeps the video worker for itself')
  pool.finished('comfyui-video', 'p1')
  assertEquals(starts.at(-1), 'v@comfyui-video!', 'the video is next on its card, which is freed first')
  pool.finished('comfyui-video', 'v')
  assertEquals(starts.at(-1), 'p4@comfyui-video!', 'with no video waiting, pictures take the video worker again and eject H3 from it')
})

test('pool: video never runs on the other worker, and a video after a video does not free the card', () => {
  const { pool, starts, submit } = recorded([VIDEO, OTHER])
  submit('v1', 'comfyui-video')
  submit('v2', 'comfyui-video')
  assertEquals(starts, ['v1@comfyui-video!'])
  pool.finished('comfyui-video', 'v1')
  assertEquals(starts, ['v1@comfyui-video!', 'v2@comfyui-video'])
})

test('pool: with the video engine off, the one worker runs video ahead of waiting pictures', () => {
  const { pool, starts, submit } = recorded([OTHER])
  submit('p1', 'comfyui')
  submit('p2', 'comfyui')
  submit('v', 'comfyui-video')
  assertEquals(starts, ['p1@comfyui'])
  pool.finished('comfyui', 'p1')
  assertEquals(starts, ['p1@comfyui', 'v@comfyui!'])
  pool.finished('comfyui', 'v')
  assertEquals(starts.at(-1), 'p2@comfyui!', 'pictures after a video free the card of H3')
})

test('pool: a worker that is down gets nothing; video waits for its own worker to come up', () => {
  const { pool, starts, submit } = recorded([{ ...VIDEO, up: false }, OTHER])
  submit('p1', 'comfyui')
  submit('v', 'comfyui-video')
  submit('p2', 'comfyui')
  assertEquals(starts, ['p1@comfyui'])
  pool.update([VIDEO, OTHER])
  assertEquals(starts, ['p1@comfyui', 'v@comfyui-video!'])
  pool.finished('comfyui', 'p1')
  assertEquals(starts.at(-1), 'p2@comfyui')
})

test('pool: withdraw takes a waiting job out; finished for another job id changes nothing', () => {
  const { pool, starts, submit } = recorded([OTHER])
  submit('a', 'comfyui')
  submit('b', 'comfyui')
  submit('c', 'comfyui')
  assertEquals(pool.withdraw('b'), true)
  assertEquals(pool.withdraw('a'), false, 'a running job is not waiting')
  pool.finished('comfyui', 'zzz')
  assertEquals(starts, ['a@comfyui'])
  pool.finished('comfyui', 'a')
  assertEquals(starts, ['a@comfyui', 'c@comfyui'])
  assertEquals(pool.waiting('comfyui'), [])
})

test('pool: the views count per kind and show each worker, the video worker first', () => {
  const { pool, submit } = recorded([OTHER, { ...VIDEO, up: false }])
  submit('p1', 'comfyui')
  submit('p2', 'comfyui')
  submit('v', 'comfyui-video')
  assertEquals(pool.lanes(), [
    { lane: 'comfyui', capacity: 1, running: 1, queued: 1 },
    { lane: 'comfyui-video', capacity: 0, running: 0, queued: 1 },
  ])
  assertEquals(pool.workers(), [
    { worker: 'comfyui-video', up: false, video: true, running: null },
    { worker: 'comfyui', up: true, video: false, running: 'comfyui' },
  ])
})

test('pool: a pinned job runs only on its worker; a free worker takes the oldest job it may run', () => {
  const { pool, starts, submit } = recorded([VIDEO, OTHER])
  submit('p1', 'comfyui')
  submit('p2', 'comfyui')
  submit('m1', 'comfyui', 'comfyui')
  submit('m2', 'comfyui', 'comfyui')
  submit('p3', 'comfyui')
  assertEquals(starts, ['p1@comfyui-video', 'p2@comfyui'])
  pool.finished('comfyui-video', 'p1')
  assertEquals(starts.at(-1), 'p3@comfyui-video', 'the video worker skips the jobs pinned to the other one')
  pool.finished('comfyui', 'p2')
  assertEquals(starts.at(-1), 'm1@comfyui')
  pool.finished('comfyui', 'm1')
  assertEquals(starts.at(-1), 'm2@comfyui')
})

test('pool: a pinned job waits for its worker to come up and ignores a pin to a worker that is not in the pool', () => {
  const { pool, starts, submit } = recorded([VIDEO, { ...OTHER, up: false }])
  submit('m', 'comfyui', 'comfyui')
  submit('p', 'comfyui')
  assertEquals(starts, ['p@comfyui-video'])
  pool.update([VIDEO, OTHER])
  assertEquals(starts, ['p@comfyui-video', 'm@comfyui'])
  const single = recorded([OTHER])
  single.submit('x', 'comfyui', 'comfyui-video')
  assertEquals(single.starts, ['x@comfyui'], 'no video worker in the pool: the pin is ignored')
})

test('pool: pictures that take the video worker after a video eject H3 (the card is freed); the next video frees it again; pictures after pictures do not', () => {
  const { pool, starts, submit } = recorded([VIDEO, OTHER])
  submit('v1', 'comfyui-video')
  pool.finished('comfyui-video', 'v1')
  submit('p1', 'comfyui')
  assertEquals(starts, ['v1@comfyui-video!', 'p1@comfyui-video!'])
  pool.finished('comfyui-video', 'p1')
  submit('p2', 'comfyui')
  submit('v2', 'comfyui-video')
  assertEquals(starts, ['v1@comfyui-video!', 'p1@comfyui-video!', 'p2@comfyui-video'])
  pool.finished('comfyui-video', 'p2')
  assertEquals(starts.at(-1), 'v2@comfyui-video!')
})

const FAST = { id: 'GPU-fast', name: 'NVIDIA GeForce RTX 4090', fast: true }
const SLOW = { id: 'GPU-slow', name: 'NVIDIA GeForce RTX 3090 Ti', fast: false }

test('pool: an engine job waits for the job on its card, holds new work back, and is told which workers to free', () => {
  const { pool, starts, submit } = recorded([{ ...VIDEO, card: SLOW.id }, { ...OTHER, card: FAST.id }])
  pool.cards([FAST, SLOW])
  const engines: string[] = []
  submit('p1', 'comfyui', 'comfyui')
  assertEquals(starts, ['p1@comfyui'])
  pool.enqueueEngine('e1', 'fast', (card, free) => { engines.push(`e1@${card.name}:${free.join()}`) })
  assertEquals(engines, [], 'the picture on that card finishes first')
  submit('p2', 'comfyui', 'comfyui')
  assertEquals(starts, ['p1@comfyui'], 'pinned there: it waits behind the engine job')
  pool.finished('comfyui', 'p1')
  assertEquals(engines, [`e1@${FAST.name}:${OTHER.url}`])
  assertEquals(starts, ['p1@comfyui'], 'the card is the engine job\'s now')
  submit('p3', 'comfyui')
  assertEquals(starts.at(-1), 'p3@comfyui-video', 'other work takes the other card')
  pool.finishedEngine('e1')
  assertEquals(starts.at(-1), 'p2@comfyui')
})

test('pool: engine jobs take turns on a card and each card runs one', () => {
  const { pool } = recorded([])
  pool.cards([FAST, SLOW])
  const engines: string[] = []
  const start = (name: string) => (card: { name: string }) => { engines.push(`${name}@${card.name}`) }
  pool.enqueueEngine('a', 'fast', start('a'))
  pool.enqueueEngine('b', 'fast', start('b'))
  pool.enqueueEngine('c', 'other', start('c'))
  assertEquals(engines, [`a@${FAST.name}`, `c@${SLOW.name}`])
  assertEquals(pool.cardViews().map((card) => [card.running, card.queued]), [['a', 1], ['c', 0]])
  pool.withdraw('b')
  pool.finishedEngine('a')
  assertEquals(engines.length, 2)
  pool.enqueueEngine('d', 'fast', start('d'))
  assertEquals(engines.at(-1), `d@${FAST.name}`)
})
