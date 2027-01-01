import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { createDiskFileStore } from '../../../src/server/storage/file-store.ts'
import { createScratchStore } from '../../../src/plugins/video/scratch/server/store.ts'
import { newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { uuidv7 } from '../../../src/lib/ids.ts'
import { askedSize } from '../../../src/lib/video/asked.ts'
import {
  finishRun, type H3Run, newRun, nextRunAction, pruneRun, replanRun, RUN_GRACE_MS, RUN_TRIES, type RunRow, type RunTake, type RunWorld, settleRun, stepRun, switchRun,
  wordsRequest, runProgress, runShots,
} from '../../../src/plugins/video/scratch/domain/h3run.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const row = (id: string, prompt = 'words', done = false): RunRow => ({ id, prompt, done })
const world = (rows: RunRow[], extra: Partial<RunWorld> = {}): RunWorld => ({ rows, takes: [], agentBusy: false, rendering: false, now: 1_000_000, ...extra })
const take = (id: string, rowId: string, state: RunTake['state'], error: string | null = null): RunTake => ({ id, rowId, state, error })
const started = (extra: Partial<H3Run> = {}): H3Run => ({ ...switchRun(newRun({ recipe: 'turbo', now: 0 }), true, 0, { goal: 'a chase', shots: 3 }), ...extra })

test('a run walks the videos in order: words, render, then the next video, then finishes at its count', () => {
  let run = started()
  // video 1 has no words: words first
  let action = nextRunAction(run, world([row('a', '')]))
  assert(action.kind === 'words' && action.rowId === 'a', JSON.stringify(action))
  // words written, not rendered: render
  action = nextRunAction(run, world([row('a')]))
  assert(action.kind === 'take' && action.index === 0)
  // rendered: continue into a new video
  action = nextRunAction(run, world([row('a', 'w', true)]))
  assert(action.kind === 'video' && action.rowId === 'a')
  // never works below a video that owes something
  action = nextRunAction(run, world([row('a', 'w', false), row('b', 'w', true)]))
  assert(action.kind === 'take' && action.rowId === 'a')
  // three videos done: finished
  action = nextRunAction(run, world([row('a', 'w', true), row('b', 'w', true), row('c', 'w', true)]))
  assert(action.kind === 'finish')
  run = finishRun(run, 5)
  assert(!run.on && run.finishedAt === 5 && nextRunAction(run, world([row('a')])).kind === 'none')
  // with no count it never finishes
  assert(nextRunAction(started({ shots: null }), world([row('a', 'w', true), row('b', 'w', true), row('c', 'w', true)])).kind === 'video')
})

test('a run waits while Bit or a render is busy, and while a step has not landed', () => {
  const run = started()
  assert(nextRunAction(run, world([row('a')], { agentBusy: true })).kind === 'wait')
  assert(nextRunAction(run, world([row('a')], { rendering: true })).kind === 'wait')
  const stepping = stepRun(run, { kind: 'take', rowId: 'a', takeId: 't1', at: 1 }, 1)
  assert(nextRunAction(stepping, world([row('a')])).kind === 'wait')
  assert(nextRunAction(switchRun(run, false, 2), world([row('a')])).kind === 'none')
})

test('a continued video owes its own words and render; steering words are dropped once the chain is whole', () => {
  const run = stepRun(started({ feedback: 'darker' }), { kind: 'video', fromRowId: 'a', rows: 1, at: 1 }, 1)
  const settled = settleRun(run, world([row('a', 'w', true), row('b', 'w (copy)', false)]))
  assert(settled.step === null && settled.owed.b?.words && settled.owed.b?.take && settled.feedback === '')
  const next = nextRunAction(settled, world([row('a', 'w', true), row('b', 'w (copy)', false)]))
  assert(next.kind === 'words' && next.rowId === 'b')
})

test('words land when the prompt changes; an unchanged prompt after the grace is a try, then a pause', () => {
  const now = 1_000_000
  let run = stepRun(started({ owed: { a: { words: true, take: true } } }), { kind: 'words', rowId: 'a', was: 'old', at: now }, now)
  // still writing (busy, or inside the grace): unchanged
  assert(settleRun(run, world([row('a', 'old')], { agentBusy: true, now: now + RUN_GRACE_MS * 3 })) === run)
  assert(settleRun(run, world([row('a', 'old')], { now: now + 10 })) === run)
  // written: the words debt clears, the render stays owed
  const landed = settleRun(run, world([row('a', 'new')], { now: now + 10 }))
  assert(landed.step === null && !landed.owed.a?.words && landed.owed.a?.take)
  // not written: tries, with backoff, then a pause saying why
  for (let attempt = 1; attempt < RUN_TRIES; attempt++) {
    run = settleRun(run, world([row('a', 'old')], { now: run.step!.at + RUN_GRACE_MS + 1 }))
    assert(run.on && run.step === null && run.tries['words:a'] === attempt && run.waitUntil > 0)
    assert(nextRunAction(run, world([row('a', 'old')], { now: run.waitUntil - 1 })).kind === 'wait')
    run = stepRun(run, { kind: 'words', rowId: 'a', was: 'old', at: run.waitUntil }, run.waitUntil)
  }
  run = settleRun(run, world([row('a', 'old')], { now: run.step!.at + RUN_GRACE_MS + 1 }))
  assert(!run.on && run.error?.includes("video 1's prompt"), String(run.error))
})

test('renders: ready clears, failed retries then pauses, a restart retries free, a stop by the user pauses', () => {
  const base = stepRun(started({ owed: { a: { take: true } } }), { kind: 'take', rowId: 'a', takeId: 't1', at: 1 }, 1)
  assert(settleRun(base, world([row('a')], { takes: [take('t1', 'a', 'running')] })) === base)
  const ready = settleRun(base, world([row('a', 'w', true)], { takes: [take('t1', 'a', 'ready')] }))
  assert(ready.step === null && !ready.owed.a)
  const restarted = settleRun(base, world([row('a')], { takes: [take('t1', 'a', 'failed', 'Interrupted by a restart.')] }))
  assert(restarted.on && restarted.step === null && !restarted.tries['take:a'] && restarted.owed.a?.take)
  let run = base
  for (let attempt = 1; attempt < RUN_TRIES; attempt++) {
    run = settleRun(run, world([row('a')], { takes: [take('t1', 'a', 'failed', 'out of memory')] }))
    assert(run.on && run.tries['take:a'] === attempt)
    run = stepRun(run, { kind: 'take', rowId: 'a', takeId: 't1', at: 2 }, 2)
  }
  run = settleRun(run, world([row('a')], { takes: [take('t1', 'a', 'failed', 'out of memory')] }))
  assert(!run.on && run.error?.includes('out of memory'))
  const stopped = settleRun(base, world([row('a')], { takes: [] }))
  assert(!stopped.on && stopped.error?.includes('stopped'))
})

test('replan from video N invalidates N and below only, rewrites with feedback, drops a step in range and names its take', () => {
  const rows = [row('a', 'w', true), row('b', 'w', true), row('c', 'w', true), row('d', 'w', true)]
  const run = stepRun(started({ shots: 4, beats: ['one', 'two', 'three', 'four'] }), { kind: 'take', rowId: 'c', takeId: 'tc', at: 1 }, 1)
  const { run: next, cancel } = replanRun(run, rows, { from: 1, feedback: 'her coat is red', beats: ['two again', 'three again'] }, 5)
  assert(!next.owed.a, 'finished work above stays')
  assert(next.owed.b?.words && next.owed.b?.take && next.owed.c?.words && next.owed.d?.take)
  assert(next.step === null && cancel === 'tc' && next.on && next.feedback === 'her coat is red')
  assert(next.beats.join('|') === 'one|two again|three again')
  // the chain re-runs top down from N
  const action = nextRunAction(next, world(rows))
  assert(action.kind === 'words' && action.rowId === 'b')
  const prompt = wordsRequest(next, 1, 4)
  assert(prompt.includes('her coat is red') && prompt.includes('two again') && prompt.includes('a chase'))
  // a range, renders only: words stand
  const ranged = replanRun(started(), rows, { from: 1, to: 2 }, 5).run
  assert(ranged.owed.b?.take && !ranged.owed.b?.words && ranged.owed.c?.take && !ranged.owed.d)
  // a step above the range keeps going
  const above = stepRun(started(), { kind: 'take', rowId: 'a', takeId: 'ta', at: 1 }, 1)
  const kept = replanRun(above, rows, { from: 2 }, 5)
  assert(kept.run.step?.kind === 'take' && kept.cancel === null)
  let threw = false
  try { replanRun(started(), rows, { from: 9 }, 5) } catch { threw = true }
  assert(threw)
})

test('a deleted video is pruned from the run', () => {
  const run = stepRun(started({ owed: { a: { take: true }, gone: { words: true } }, tries: { 'take:gone': 1 } }), { kind: 'words', rowId: 'gone', was: '', at: 1 }, 1)
  const pruned = pruneRun(run, [row('a')])
  assert(!pruned.owed.gone && pruned.owed.a && !pruned.tries['take:gone'] && pruned.step === null)
  assert(pruneRun(pruned, [row('a')]) === pruned)
})

test('the run is saved beside the session and read back after a restart, where it resumes', async () => {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-h3run-test-'))
  try {
    const store = createScratchStore(createDiskFileStore(root))
    const session = await store.create({ ...newSession({ id: uuidv7(), name: 'Run', mode: 'quality', now: 1 }), kind: 'test' })
    assert(await store.run(session.id) === null)
    const stepping = stepRun(started({ owed: { a: { take: true } } }), { kind: 'take', rowId: 'a', takeId: 't1', at: 1 }, 1)
    await store.updateRun(session.id, () => stepping)
    // a new process: a fresh store on the same folder reads the run as it was, and the view carries it
    const again = createScratchStore(createDiskFileStore(root))
    const read = await again.run(session.id)
    assert(read?.on && read.step?.kind === 'take' && read.owed.a?.take)
    assert((await again.view(session.id))?.run?.step?.kind === 'take')
    // the interrupted render is tried again without counting, and the run carries on
    const resumed = settleRun(read, world([row('a')], { takes: [take('t1', 'a', 'failed', 'Interrupted by a restart.')] }))
    assert(resumed.on && nextRunAction(resumed, world([row('a')])).kind === 'take')
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})

test('originals mode: each new video is its own; the request says so and carries the picture\'s story; progress counts', () => {
  const run = { ...started({ shots: 3 }), mode: 'fresh' as const, notes: { b: 'made from a neon street prompt' } }
  const text = wordsRequest(run, 1, 3, 'b')
  assert(text.includes('original of its own') && text.includes('neon street') && !text.includes('last frame of video 1'), text)
  assert(nextRunAction(run, world([row('a', 'w', true)])).kind === 'video')
  const progress = runProgress(stepRun(run, { kind: 'take', rowId: 'b', takeId: 't', at: 1 }, 1), [{ id: 'a', done: true }, { id: 'b', done: false }])
  assert(progress.done === 1 && progress.at === 2 && progress.total === 3)
})

test('start_auto\'s videos: the number the request states, whatever was passed, never fewer than the beats; none stated, what was passed', () => {
  const videos = (request: string) => askedSize(request).videos
  assert(runShots(videos('[Video 1] keep it going for 12 videos'), 5, 3, 1) === 12)
  assert(runShots(videos('make 4 more videos'), undefined, 0, 3) === 7)
  assert(runShots(videos('up to 6 videos'), 10, 0, 1) === 6 && runShots(videos('up to 6 videos'), 4, 0, 1) === 4)
  assert(runShots(videos('make 2 videos'), undefined, 5, 1) === 5, 'never fewer than the beats given')
  assert(runShots(videos('keep it going'), 9, 0, 1) === 9 && runShots(videos('keep it going'), undefined, 0, 1) === undefined)
})
