import { test } from 'bun:test'
import { deepStrictEqual, equal, match, ok, throws } from 'node:assert/strict'
import { type Character, type LiveState, type Run, type RunFile, type StageId, STAGES } from '../../src/plugins/characters/contracts/types.ts'
import {
  characterRecord, characterValues, failures, isWorking, lookFile, outOfDate, runNamed, runRecord, settingsOf, settingsWords, stageLine, stageNamed,
  waitKey, workingWords,
} from '../../src/plugins/characters/server/agent/words.ts'

/** What Bit reads about a character: his State, his tools' answers, how he names stages and runs, and the brief's adult guard. */

const image = (path: string, role: string, view: string | null = null, label = path): RunFile => ({ path, kind: 'image', role, label, bytes: 10, layer: null, view })

function run(stage: StageId, id: string, patch: Partial<Run> = {}): Run {
  return {
    id, stage, status: 'done', by: 'user', createdAt: 1000, startedAt: 1000, endedAt: 5000, params: {}, from: {}, steps: [], files: [], metrics: [], gates: [],
    error: null, ...patch,
  }
}

function character(description = 'a tall woman'): Character {
  return {
    id: 'yuki', name: 'Yuki', createdAt: 0, updatedAt: 0,
    brief: { description, heightCm: 170, adult: true, style: 'anime', engine: '', plan: 'human' },
    stages: Object.fromEntries(STAGES.map((stage) => [stage, { runs: [], picked: null }])) as unknown as Character['stages'],
  }
}

function withRun(base: Character, item: Run, picked = item.status === 'done'): Character {
  const state = base.stages[item.stage]
  return { ...base, stages: { ...base.stages, [item.stage]: { runs: [...state.runs, item], picked: picked ? item.id : state.picked } } }
}

const gate = (ok: boolean) => ({ id: 'dev', label: 'Distance from the sculpt', ok, value: ok ? 1 : 2.1, limit: 1.5, unit: 'mm', comparison: '<=' as const, hint: 'Raise the smoothness.' })
const metric = (id: string, value: number) => ({ id, label: id, value, unit: 'mm', group: 'Fit' })

test('a stage line says its state, its runs, the pick\'s key numbers and the checks that missed', () => {
  let made = character()
  equal(stageLine(made, 'skin'), '- Skin (skin): not made yet')
  made = withRun(made, run('skin', 's1', { metrics: Array.from({ length: 9 }, (_, index) => metric(`m${index}`, index)), gates: [gate(false)] }))
  const line = stageLine(made, 'skin')
  match(line, /1 run, run 1 picked/)
  // at most six numbers in the State
  match(line, /m5 5 mm/)
  ok(!line.includes('m6'))
  match(line, /checks missed: Distance from the sculpt/)
})

test('the State values: brief, stages, what runs, what is out of date and what failed', () => {
  let made = character('')
  made = withRun(made, run('design', 'd1'))
  made = withRun(made, run('views', 'v1', { from: { design: 'd1' } }))
  made = withRun(made, run('design', 'd2'))
  made = withRun(made, run('skin', 's2', { status: 'failed', error: 'The solve did not converge.' }), false)
  const values = characterValues(made, null)
  equal(values.description, null)
  equal(values.height, '170 cm')
  equal(values.stages.split('\n').length, 10)
  equal(values.working, null)
  deepStrictEqual(outOfDate(made), ['- Views: made from an older design'])
  match(values.out_of_date ?? '', /Views/)
  deepStrictEqual(failures(made), ['- Skin, run 1 failed: The solve did not converge.'])
})

test('what runs now: the stage, its step and progress, and what waits', () => {
  const working = run('skin', 's1', {
    status: 'running', endedAt: null,
    steps: [
      { id: 'a', label: 'Fetching', lane: 'app', status: 'done', startedAt: 1, endedAt: 2, progress: 1, note: '', jobId: null, log: [], error: null },
      { id: 'b', label: 'Solving the skin', lane: 'anatomy', status: 'running', startedAt: 2, endedAt: null, progress: 0.5, note: 'pass 3 of 6', jobId: null, log: [], error: null },
    ],
  })
  const live: LiveState = { characterId: 'yuki', run: working, queued: [{ runId: 'f1', stage: 'flesh' }], preview: null }
  equal(workingWords(live), 'Skin is working (75% of the run) · step 2 of 2: Solving the skin 50%, pass 3 of 6 · waiting: Muscle and fat')
  equal(workingWords({ characterId: 'yuki', run: null, queued: [], preview: null }), null)
  ok(isWorking(live))
  ok(!isWorking(null))
  // a wait ends when the step moves on, the run ends or the queue changes
  const moved: LiveState = { ...live, run: { ...working, steps: [working.steps[0]!, { ...working.steps[1]!, status: 'done' }] } }
  ok(waitKey(live) !== waitKey(moved))
  equal(waitKey(live), waitKey({ ...live, run: { ...working, steps: [working.steps[0]!, { ...working.steps[1]!, progress: 0.9 }] } }))
  ok(waitKey(live) !== waitKey({ ...live, queued: [] }))
})

test('runs are named by number, picked, newest or id; stages by id or label', () => {
  let made = character()
  made = withRun(made, run('skin', 'a1'))
  made = withRun(made, run('skin', 'b2', { status: 'failed' }), false)
  equal(runNamed(made, 'skin', 1).id, 'a1')
  equal(runNamed(made, 'skin', 'run 2').id, 'b2')
  equal(runNamed(made, 'skin', '#2').id, 'b2')
  equal(runNamed(made, 'skin', 'picked').id, 'a1')
  equal(runNamed(made, 'skin', 'newest').id, 'b2')
  equal(runNamed(made, 'skin', 'B2').id, 'b2')
  throws(() => runNamed(made, 'skin', 3), /runs 1 to 2/)
  throws(() => runNamed(made, 'paint', 1), /no runs yet/)
  equal(stageNamed('Muscle and fat'), 'flesh')
  equal(stageNamed(' SKIN '), 'skin')
  equal(stageNamed('Hair'), 'hair')
  throws(() => stageNamed('clothes'), /The stages are design, views, sculpt, skeleton, flesh, skin, paint, hair, rig, motion\./)
})

test('a run in an answer: number, state, pick, settings, numbers and checks', () => {
  let made = character()
  made = withRun(made, run('flesh', 's1', { by: 'bit', params: { fairness: 0.5, bodyFat: 0.4 }, metrics: [metric('gap', 1.234)], gates: [gate(false)], error: 'Distance from the sculpt failed.' }))
  const record = runRecord(made, made.stages.flesh.runs[0]!)
  equal(record.run, 1)
  equal(record.by, 'Bit')
  equal(record.picked, true)
  deepStrictEqual(record.settings, { fairness: '0.5', bodyFat: '0.4' })
  deepStrictEqual(record.numbers, ['gap 1.23 mm'])
  deepStrictEqual(record.checks, ['Distance from the sculpt missed (2.1 mm, at most 1.5 mm): Raise the smoothness.'])
  const short = runRecord(made, made.stages.flesh.runs[0]!, false)
  deepStrictEqual(short.missed_checks, ['Distance from the sculpt'])
  const whole = characterRecord(made, null)
  equal((whole.brief as { adult: boolean }).adult, true)
  equal((whole.stages as unknown[]).length, 10)
  equal(whole.working, 'nothing runs')
})

test('look shows the design, the views sheet or one view, and a grow stage\'s contact sheet', () => {
  equal(lookFile(run('design', 'd', { files: [image('words.png', 'words'), image('concept.png', 'concept')] })).path, 'concept.png')
  const views = run('views', 'v', { files: [image('views/front.png', 'view', 'front', 'Front'), image('sheet.png', 'sheet')] })
  // the design's other pictures by name
  const made = run('design', 'd', { files: [image('concept.png', 'concept'), image('portrait.png', 'portrait'), image('hair.png', 'hair-picture')] })
  equal(lookFile(made, 'portrait').path, 'portrait.png')
  equal(lookFile(made, 'Hair').path, 'hair.png')
  equal(lookFile(made, 'body').path, 'concept.png')
  throws(() => lookFile(made, 'face'), /The pictures are body, portrait, hair/)
  throws(() => lookFile(run('design', 'd', { files: [image('concept.png', 'concept')] }), 'hair'), /made no hair picture/)
  equal(lookFile(views).path, 'sheet.png')
  equal(lookFile(views, 'FRONT').path, 'views/front.png')
  throws(() => lookFile(views, 'top'), /The views are front/)
  const kept = run('views', 'v', { files: [image('views/front.png', 'view', 'front', 'Front'), image('references/front.png', 'reference', 'front', 'Front'), image('sheet.png', 'sheet')] })
  equal(lookFile(kept, 'front').path, 'references/front.png', 'one view is shown in its own colours when the run kept them')
  equal(lookFile(run('skin', 's', { files: [image('look.png', 'look')] })).path, 'look.png')
  throws(() => lookFile(run('skin', 's', { status: 'running' })), /working/)
  throws(() => lookFile(run('skin', 's')), /kept no picture/)
})

test('settings come as the stage declares them, and every stage\'s settings are listed', () => {
  deepStrictEqual(settingsOf('flesh', { fairness: '0.7', symmetry: 0.2 }), { fairness: 0.7, symmetry: 0.2 })
  deepStrictEqual(settingsOf('skin', { detail: 'off' }), { detail: false })
  deepStrictEqual(settingsOf('design', { seed: 42 }), { seed: '42' })
  // an unknown name is left for the runner's check, which says what is wrong
  deepStrictEqual(settingsOf('skin', { hair: 'long' }), { hair: 'long' })
  const listed = settingsWords()
  match(listed, /flesh\.fairness: number 0 to 1, default 0\.5/)
  match(listed, /skin\.detail: true or false/)
  match(listed, /sculpt\.hi3d: true or false/)
  match(listed, /skeleton\.build: one of auto, female, male/)
})
