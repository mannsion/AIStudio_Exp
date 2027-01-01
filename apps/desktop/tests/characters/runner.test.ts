import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import type { StageContext, StageExecutor } from '../../src/plugins/characters/contracts/runner.ts'
import type { Character, CharactersChanged, LiveState, Run, StageId } from '../../src/plugins/characters/contracts/types.ts'
import { newCharacter, summarize } from '../../src/plugins/characters/domain/character.ts'
import { runFileOf } from '../../src/plugins/characters/domain/files.ts'
import { createRunner, RESTART_ERROR } from '../../src/plugins/characters/server/runner.ts'
import { createCharactersStore } from '../../src/plugins/characters/server/store.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { rejects } from 'node:assert/strict'

function assert(value: unknown, message: string): asserts value { if (!value) throw new Error(message) }
function equal<T>(actual: T, expected: T, message: string) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`${message}: ${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

async function setup(executors: Partial<Record<StageId, StageExecutor>>) {
  const dir = await mkdtemp(join(tmpdir(), 'characters-runner-'))
  const store = createCharactersStore(createDiskFileStore(dir))
  const character = await store.create(newCharacter('c1', 'Yuki', { heightCm: 162 }, 1))
  const lives: LiveState[] = []
  const changes: CharactersChanged[] = []
  const order: string[] = []
  const runner = createRunner({
    executor: async (stage) => {
      const executor = executors[stage]
      if (!executor) throw new Error(`no executor for ${stage}`)
      return async (context) => { order.push(stage); return await executor(context) }
    },
    publishLive: (_workspace, state) => lives.push(state),
    publishChanged: (_workspace, change) => changes.push(change),
    liveMs: 0,
  })
  const workspace = { workspaceId: 'ws', store }
  /** Waits until the record satisfies `test` (the runner works in the background). */
  async function until(test: (character: Character) => boolean, what: string): Promise<Character> {
    for (let i = 0; i < 400; i++) {
      const current = await store.get(character.id)
      if (test(current) && !runner.known(store.key, character.id).size) { await sleep(5); return await store.get(character.id) }
      await sleep(5)
    }
    throw new Error(`timed out waiting for ${what}`)
  }
  return { dir, store, character, runner, workspace, lives, changes, order, until, cleanup: () => rm(dir, { recursive: true, force: true }) }
}

const ok: StageExecutor = async () => ({ metrics: [], gates: [] })
const runOf = (character: Character, stage: StageId, index = 0): Run => character.stages[stage].runs[index]

test('a run records its steps and files, is picked, and the live state ends idle', async () => {
  const t = await setup({
    skeleton: async (context: StageContext) => {
      const step = context.step('Placing the skeleton', 'anatomy')
      step.progress(0.5, 'half')
      step.log('a line')
      step.job('job-1')
      await context.write(runFileOf('skeleton.glb'), new Uint8Array([1, 2, 3]))
      step.preview({ path: 'skeleton.glb', kind: 'mesh', label: 'Skeleton', layer: 'skeleton' })
      step.done('placed')
      return { metrics: [{ id: 'm', label: 'M', value: 1, unit: 'mm', group: 'g' }], gates: [{ id: 'g', label: 'G', ok: true, value: 1, limit: 2, unit: 'mm', comparison: '<=', hint: '' }] }
    },
  })
  try {
    const { runIds } = await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { params: { symmetry: false } })
    equal(runIds.length, 1, 'one run')
    const done = await t.until((c) => runOf(c, 'skeleton')?.status === 'done', 'the run to finish')
    const run = runOf(done, 'skeleton')
    equal(run.params, { symmetry: false, build: 'auto' }, 'params kept, defaults filled in')
    equal(done.stages.skeleton.picked, run.id, 'the first finished run is picked')
    equal(run.steps.map((step) => [step.label, step.status, step.jobId, step.progress, step.note]), [['Placing the skeleton', 'done', 'job-1', 1, 'placed']], 'the step')
    equal(run.steps[0].log, ['a line'], 'the step log')
    equal(run.files.map((file) => [file.path, file.role, file.layer, file.bytes]), [['skeleton.glb', 'skeleton', 'skeleton', 3]], 'the file')
    equal(run.metrics.length, 1, 'metrics')
    const bytes = await t.store.readRunFile('c1', 'skeleton', run.id, 'skeleton.glb')
    equal([...bytes ?? []], [1, 2, 3], 'the bytes are in the run folder')
    // the live states are announced after the record: wait for them instead of a fixed pause, which a busy machine outruns
    const settled = () => t.lives.some((live) => live.preview) && t.lives.at(-1)?.run === null
    for (let waited = 0; !settled() && waited < 3000; waited += 10) await sleep(10)
    const previewed = t.lives.find((live) => live.preview)
    assert(previewed?.preview?.url.endsWith(`/files/skeleton/${run.id}/skeleton.glb`), 'the preview names the run file')
    equal(t.lives.at(-1)?.run, null, 'the last live state is idle')
    assert(t.changes.some((change) => change.characterId === 'c1' && !change.removed), 'record changes are announced')
  } finally { await t.cleanup() }
})

test('madeFrom reaches the run an upstream run was made from, and only through an upstream stage', async () => {
  let seen: string | null = null
  let refused = ''
  const t = await setup({
    views: ok,
    sculpt: ok,
    skeleton: async (context) => {
      seen = context.madeFrom('sculpt', 'views')?.run.id ?? null
      try { context.madeFrom('skin', 'views') } catch (error) { refused = (error as Error).message }
      return { metrics: [], gates: [] }
    },
  })
  try {
    const { runIds } = await t.runner.enqueue(t.workspace, 'c1', 'views', { through: 'skeleton' })
    await t.until((c) => runOf(c, 'skeleton')?.status === 'done', 'the chain')
    equal(seen, runIds[0], 'the views the sculpt was made from')
    assert(/does not read/.test(refused), `a stage that is not upstream is refused: ${refused}`)
  } finally { await t.cleanup() }
})

test('a lone rerun that succeeds becomes the pick; one that fails does not; the stage below shows out of date', async () => {
  let fail = false
  const t = await setup({ skeleton: async () => { if (fail) throw new Error('broke'); return { metrics: [], gates: [] } }, flesh: ok })
  try {
    const first = await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'flesh' })
    await t.until((c) => runOf(c, 'flesh')?.status === 'done', 'the chain')
    const again = await t.runner.enqueue(t.workspace, 'c1', 'skeleton')
    const moved = await t.until((c) => runOf(c, 'skeleton', 1)?.status === 'done', 'the rerun')
    equal(moved.stages.skeleton.picked, again.runIds[0], 'the newest finished run is picked')
    equal(moved.stages.skeleton.runs.length, 2, 'the older run stays')
    equal(summarize(moved).stages.flesh, 'stale', 'flesh made from the old pick is out of date')
    equal(moved.stages.flesh.runs.length, 1, 'nothing below is deleted or run again')
    fail = true
    await t.runner.enqueue(t.workspace, 'c1', 'skeleton')
    const kept = await t.until((c) => runOf(c, 'skeleton', 2)?.status === 'failed', 'the failed rerun')
    equal(kept.stages.skeleton.picked, again.runIds[0], 'a failed run never moves the pick')
    assert(first.runIds[0] !== again.runIds[0], 'two runs')
    await sleep(5)
    const journal = new TextDecoder().decode(await readFile(`${t.dir}/characters/c1/journal.jsonl`).then((b) => new Uint8Array(b)))
    assert(journal.includes(`The pick moved to the new run from run ${first.runIds[0]}.`), 'the journal says the pick moved and from which run')
  } finally { await t.cleanup() }
})

test('bad params are refused before anything is queued', async () => {
  const t = await setup({ flesh: ok })
  try {
    let message = ''
    try { await t.runner.enqueue(t.workspace, 'c1', 'flesh', { params: { fairness: 3 } }) } catch (error) { message = (error as Error).message }
    assert(/between 0 and 1/.test(message), `refused in words: ${message}`)
    equal((await t.store.get('c1')).stages.flesh.runs.length, 0, 'nothing recorded')
  } finally { await t.cleanup() }
})

test('runs of one character go one at a time in the order they were queued', async () => {
  let release!: () => void
  const gate = new Promise<void>((resolve) => { release = resolve })
  let running = 0, most = 0
  const slow = (wait: boolean): StageExecutor => async () => {
    running++; most = Math.max(most, running)
    if (wait) await gate
    await sleep(2)
    running--
    return { metrics: [], gates: [] }
  }
  const t = await setup({ skeleton: slow(true), skin: slow(false), flesh: slow(false) })
  try {
    await t.runner.enqueue(t.workspace, 'c1', 'skeleton')
    await t.runner.enqueue(t.workspace, 'c1', 'flesh')
    await t.runner.enqueue(t.workspace, 'c1', 'skin')
    const live = t.runner.live(t.store.key, 'c1')
    equal(live.queued.map((item) => item.stage), ['flesh', 'skin'], 'the queue in order')
    release()
    await t.until((c) => ['skeleton', 'skin', 'flesh'].every((stage) => runOf(c, stage as StageId)?.status === 'done'), 'all three')
    equal(t.order, ['skeleton', 'flesh', 'skin'], 'run in queue order')
    equal(most, 1, 'one at a time')
  } finally { await t.cleanup() }
})

test('through runs each later stage after the one before succeeds, each picked and reading the one before', async () => {
  const froms: Record<string, string | undefined> = {}
  const t = await setup({
    skeleton: ok,
    flesh: async (context) => { froms.flesh = context.run.from.skeleton; return { metrics: [], gates: [] } },
    skin: async (context) => { froms.skin = context.run.from.flesh; context.upstream('flesh'); return { metrics: [], gates: [] } },
  })
  try {
    const { runIds } = await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'skin' })
    equal(runIds.length, 3, 'three runs')
    const done = await t.until((c) => runOf(c, 'skin')?.status === 'done', 'the chain')
    equal([done.stages.skeleton.picked, done.stages.flesh.picked, done.stages.skin.picked], runIds, 'each picked')
    equal([froms.flesh, froms.skin], [runIds[0], runIds[1]], 'each read the run before it')
    equal(summarize(done).stages.skin, 'done', 'a skin made from the flesh before it is current')
  } finally { await t.cleanup() }
})

test('a run whose checks missed ends done, keeps its files, is picked, and the chain goes on to the next stage', async () => {
  const t = await setup({
    skeleton: ok,
    flesh: async (context) => {
      await context.write(runFileOf('fat.glb'), new Uint8Array([9]))
      return { metrics: [], gates: [{ id: 'p95', label: 'Deviation in trusted regions', ok: false, value: 7, limit: 4, unit: 'mm', comparison: '<=', hint: 'The mold may be off.' }] }
    },
    skin: ok,
  })
  try {
    const { runIds } = await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'skin' })
    const done = await t.until((c) => runOf(c, 'skin')?.status === 'done', 'the chain to finish')
    const flesh = runOf(done, 'flesh')
    equal(flesh.status, 'done', 'flesh is done')
    equal(flesh.error, null, 'a missed check is not an error')
    equal(flesh.gates.map((gate) => [gate.id, gate.ok, gate.value, gate.limit]), [['p95', false, 7, 4]], 'the check is recorded with its numbers')
    equal(flesh.files.map((file) => file.path), ['fat.glb'], 'its files stay')
    equal([done.stages.skeleton.picked, done.stages.flesh.picked, done.stages.skin.picked], runIds, 'every run is picked')
    equal(summarize(done).stages.flesh, 'done', 'the badge is Done')
    equal(runOf(done, 'skin').error, null, 'skin ran')
    equal(t.order, ['skeleton', 'flesh', 'skin'], 'in order, every stage once')
  } finally { await t.cleanup() }
})

test('an exception fails the run and cancels only the queued stages that read it; the rest of the chain goes on', async () => {
  const t = await setup({ skeleton: ok, flesh: ok, skin: ok, paint: async () => { throw new Error('The paint service is down.') }, hair: ok, rig: ok })
  try {
    await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'rig' })
    const done = await t.until((c) => runOf(c, 'rig')?.status === 'cancelled', 'the rig after a failed paint')
    equal(runOf(done, 'paint').status, 'failed', 'paint failed')
    equal(runOf(done, 'paint').error, 'The paint service is down.', 'with the exception')
    equal(done.stages.paint.picked, null, 'a failed run is not picked')
    equal([runOf(done, 'hair').status, runOf(done, 'rig').status], ['done', 'cancelled'], 'the hair does not read paint and ran, the rig does and did not')
    equal(t.order, ['skeleton', 'flesh', 'skin', 'paint', 'hair'], 'in order')
  } finally { await t.cleanup() }
  const u = await setup({ skeleton: ok, flesh: async () => { throw new Error('The body could not be fitted.') }, skin: ok, paint: ok, hair: ok, rig: ok })
  try {
    await u.runner.enqueue(u.workspace, 'c1', 'skeleton', { through: 'rig' })
    const done = await u.until((c) => runOf(c, 'rig')?.status === 'cancelled', 'everything after a failed flesh')
    for (const stage of ['skin', 'paint', 'hair', 'rig'] as const) {
      equal(runOf(done, stage).status, 'cancelled', `${stage} not run`)
      equal(runOf(done, stage).error, 'Not run: Muscle and fat failed: The body could not be fitted.', `${stage} says why`)
    }
    equal(u.order, ['skeleton', 'flesh'], 'nothing that reads the flesh ran')
  } finally { await u.cleanup() }
})

test('cancel aborts the running run and drops a queued one', async () => {
  let aborted = false
  const t = await setup({
    skeleton: (context) => new Promise((_resolve, reject) => {
      context.step('Waiting', 'anatomy')
      context.signal.addEventListener('abort', () => { aborted = true; reject(new DOMException('Cancelled', 'AbortError')) })
    }),
    skin: ok,
  })
  try {
    const first = await t.runner.enqueue(t.workspace, 'c1', 'skeleton')
    const second = await t.runner.enqueue(t.workspace, 'c1', 'skin')
    await sleep(20)
    assert(await t.runner.cancel(t.workspace, 'c1', second.runIds[0]), 'the queued one is cancelled')
    assert(await t.runner.cancel(t.workspace, 'c1', first.runIds[0]), 'the running one is cancelled')
    const done = await t.until((c) => runOf(c, 'skeleton')?.status === 'cancelled' && runOf(c, 'skin')?.status === 'cancelled', 'both cancelled')
    assert(aborted, 'the signal was aborted')
    equal(runOf(done, 'skeleton').steps[0].status, 'cancelled', 'its step is cancelled')
    assert(!t.order.includes('skin'), 'the queued one never ran')
  } finally { await t.cleanup() }
})

test('a run left working by a restart is failed on first read, once; runs this process holds are not', async () => {
  const t = await setup({})
  try {
    const stale: Run = {
      id: 'r1', stage: 'skin', status: 'running', by: 'user', createdAt: 1, startedAt: 2, endedAt: null, params: {}, from: {},
      steps: [{ id: 's', label: 'Solving', lane: 'anatomy', status: 'running', startedAt: 2, endedAt: null, progress: 0.3, note: '', jobId: 'j', log: [], error: null }],
      files: [], metrics: [], gates: [], error: null,
    }
    await t.store.update('c1', (c) => ({ ...c, stages: { ...c.stages, skin: { runs: [stale, { ...stale, id: 'r2', status: 'queued', steps: [] }], picked: null } } }))
    const read = await t.runner.recover(t.workspace, await t.store.get('c1'))
    equal(read.stages.skin.runs.map((run) => [run.status, run.error]), [['failed', RESTART_ERROR], ['failed', RESTART_ERROR]], 'both failed')
    equal(read.stages.skin.runs[0].steps[0].status, 'failed', 'its step too')
    // a second read in this process leaves the record alone
    await t.store.update('c1', (c) => ({ ...c, stages: { ...c.stages, skin: { runs: [stale], picked: null } } }))
    const again = await t.runner.recover(t.workspace, await t.store.get('c1'))
    equal(again.stages.skin.runs[0].status, 'running', 'only the first read recovers')
  } finally { await t.cleanup() }
})

test('stop ends the work of a character before it is deleted', async () => {
  const t = await setup({
    skeleton: (context) => new Promise((_resolve, reject) => context.signal.addEventListener('abort', () => reject(new DOMException('Cancelled', 'AbortError')))),
    skin: ok,
  })
  try {
    await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'skin' })
    await sleep(20)
    await t.runner.stop(t.store.key, 'c1')
    equal(t.runner.known(t.store.key, 'c1').size, 0, 'nothing is held')
    const done = await t.store.get('c1')
    equal([runOf(done, 'skeleton').status, runOf(done, 'skin').status], ['cancelled', 'cancelled'], 'both ended')
    await sleep(5)
  } finally { await t.cleanup() }
})

test('motion runs on its own after the rig and is never part of a chain', async () => {
  const t = await setup({ rig: ok, motion: ok })
  try {
    await rejects(() => t.runner.enqueue(t.workspace, 'c1', 'rig', { through: 'motion' }), /never part of a chain/)
    await rejects(() => t.runner.enqueue(t.workspace, 'c1', 'motion', { params: {} }), /Say what the character does/)
    const { runIds } = await t.runner.enqueue(t.workspace, 'c1', 'motion', { params: { words: 'walks forward', seconds: 4 } })
    const done = await t.until((c) => runOf(c, 'motion')?.status === 'done', 'the motion')
    equal(runOf(done, 'motion').params, { words: 'walks forward', from: 'kimodo', mocap: 'gemx', seconds: 4, loop: false, inPlace: true, physicsPolish: false, seed: '', video: '' }, 'the settings kept, defaults filled in')
    equal(done.stages.motion.picked, runIds[0], 'the motion run is picked')
    equal(t.order, ['motion'], 'only the motion ran')
  } finally { await t.cleanup() }
})

test('motions queue after the rig in the order given, as part of the chain; a failed rig cancels them, a failed motion leaves the next', async () => {
  const t = await setup({ skeleton: ok, flesh: ok, skin: ok, paint: ok, hair: ok, rig: ok, motion: async (context) => { if (context.params.words === 'breaks') throw new Error('The motion model is down.'); return { metrics: [], gates: [] } } })
  try {
    await rejects(() => t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'skin', motions: [{ words: 'walks' }] }), /after a chain that ends at the rig/)
    await rejects(() => t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'rig', motions: [{ words: 'walks' }, { words: '' }] }), /Motion 2: Say what the character does/)
    equal(t.character.stages.skeleton.runs.length, 0, 'nothing was queued by a refusal')
    const { runIds } = await t.runner.enqueue(t.workspace, 'c1', 'skeleton', { through: 'rig', motions: [{ words: 'walks', seconds: 6 }, { words: 'breaks' }, { words: 'waves' }] })
    equal(runIds.length, 9 - 3 + 3 + 0, 'six stages and three motions')
    const done = await t.until((c) => c.stages.motion.runs.length === 3 && c.stages.motion.runs.every((run) => run.status !== 'queued' && run.status !== 'running'), 'the motions')
    equal(done.stages.motion.runs.map((run) => run.params.words), ['walks', 'breaks', 'waves'], 'in the order given, words kept')
    equal(done.stages.motion.runs.map((run) => run.status), ['done', 'failed', 'done'], 'a failed motion leaves the next')
    equal(t.order, ['skeleton', 'flesh', 'skin', 'paint', 'hair', 'rig', 'motion', 'motion', 'motion'], 'every stage once, the motions after the rig')
  } finally { await t.cleanup() }
  const u = await setup({ skeleton: ok, flesh: ok, skin: ok, paint: ok, hair: ok, rig: async () => { throw new Error('The rig service is down.') }, motion: ok })
  try {
    await u.runner.enqueue(u.workspace, 'c1', 'skeleton', { through: 'rig', motions: [{ words: 'walks' }, { words: 'waves' }] })
    const done = await u.until((c) => c.stages.motion.runs.length === 2 && c.stages.motion.runs.every((run) => run.status === 'cancelled'), 'the motions after a failed rig')
    equal(done.stages.motion.runs.map((run) => run.error), Array(2).fill('Not run: Rig failed: The rig service is down.'), 'each says why')
    equal(u.order.includes('motion'), false, 'no motion ran')
  } finally { await u.cleanup() }
})
