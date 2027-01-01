import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { deepStrictEqual, equal, ok } from 'node:assert/strict'
import type { StageContext, StepHandle } from '../../src/plugins/characters/contracts/runner.ts'
import { type Character, type Run, type RunFile, type StageId, STAGE_LABELS, STAGES, UPSTREAM } from '../../src/plugins/characters/contracts/types.ts'
import { blockedBy } from '../../src/plugins/characters/domain/character.ts'
import { fileInfo } from '../../src/plugins/characters/domain/files.ts'
import { BALD_NOTE, HAIR_FIT_FILES, HAIR_FIT_INPUTS, HAIRDECK_FILES, hairMeasures, hairPicture, rigHairInputs } from '../../src/plugins/characters/domain/hair.ts'
import { checkParams, opParams, stageParams } from '../../src/plugins/characters/domain/params.ts'
import { defaultShading, defaultVisible, hairShown, layerSources } from '../../src/plugins/characters/domain/view.ts'
import { HAIR_REFERENCE, STAGES as WEIGHTS, hairArgs } from '../../src/plugins/characters/server/gen/args.ts'
import '../../src/plugins/characters/server/gen/params.ts'
import { lookFile } from '../../src/plugins/characters/server/agent/words.ts'

/** The hair stage: its place among the stages, its files, settings, rules, the engine's arguments, what the viewer and the rig take. */

const ROOT = new URL('../../../../', import.meta.url)
const source = (path: string) => readFileSync(new URL(path, ROOT), 'utf8')

const file = (path: string, role: string, kind: RunFile['kind'] = 'mesh', layer: RunFile['layer'] = null): RunFile => ({ path, kind, role, label: path, bytes: 10, layer, view: null })

function run(stage: StageId, id: string, patch: Partial<Run> = {}): Run {
  return {
    id, stage, status: 'done', by: 'user', createdAt: 1000, startedAt: 1000, endedAt: 5000, params: {}, from: {}, steps: [], files: [], metrics: [], gates: [],
    error: null, ...patch,
  }
}

function character(): Character {
  return {
    id: 'yuki', name: 'Yuki', createdAt: 0, updatedAt: 0,
    brief: { description: 'a tall woman', heightCm: 170, adult: true, style: 'anime', engine: '', plan: 'human' },
    stages: Object.fromEntries(STAGES.map((stage) => [stage, { runs: [], picked: null }])) as unknown as Character['stages'],
  }
}

function withRun(base: Character, item: Run): Character {
  const state = base.stages[item.stage]
  return { ...base, stages: { ...base.stages, [item.stage]: { runs: [...state.runs, item], picked: item.status === 'done' ? item.id : state.picked } } }
}

test('hair is the eighth of ten stages, between paint and rig; it reads the design and the skin, and the rig reads it', () => {
  deepStrictEqual([...STAGES], ['design', 'views', 'sculpt', 'skeleton', 'flesh', 'skin', 'paint', 'hair', 'rig', 'motion'])
  equal(STAGE_LABELS.hair, 'Hair')
  deepStrictEqual(UPSTREAM.hair, ['design', 'skeleton', 'skin'])
  ok(UPSTREAM.rig.includes('hair'))
  // a failed hair keeps the rig from running; a failed paint keeps the rig, not the hair
  deepStrictEqual([...blockedBy('hair', ['rig'])], ['rig'])
  deepStrictEqual([...blockedBy('paint', ['hair', 'rig'])], ['rig'])
})

test('the hair files: what the hair model drew, the fitted hair reserved for the fit, and the skin\'s hair relabelled', () => {
  const table: [string, string, string, string | null, string][] = [
    ['hairdeck/hair.glb', 'hair-cards', 'mesh', null, 'Hair cards as drawn (on the model\'s own head)'],
    ['hairdeck/head.glb', 'hair-proxy', 'mesh', null, 'Hair on the model\'s head'],
    ['hairdeck/chains.json', 'hair-chains-raw', 'data', null, 'Spring chains as drawn'],
    ['hairdeck/cards.json', 'hair-cards-data', 'data', null, 'Hair cards as drawn'],
    ['hairdeck/hair_rig.npz', 'hair-rig-raw', 'data', null, 'Cards, chains and skinning as drawn'],
    ['hairdeck/prep.png', 'hair-preview', 'image', null, 'What the hair model saw and drew'],
    ['hair.cards.glb', 'hair-fitted', 'mesh', 'hair', 'Hair'],
    ['hair.rig.json', 'hair-chains', 'data', null, 'Hair chains and weights'],
    ['hair.metrics.json', 'metrics', 'data', null, 'Measurements and checks'],
    ['hair.glb', 'hair', 'mesh', 'hair', 'Hair as sculpted (where the hair is)'],
  ]
  for (const [name, role, kind, layer, label] of table) deepStrictEqual([fileInfo(name).role, fileInfo(name).kind, fileInfo(name).layer, fileInfo(name).label], [role, kind, layer, label], name)
  // every file the engine writes is kept under a known name
  for (const item of HAIRDECK_FILES) ok(fileInfo(item.path).role.startsWith('hair-'), item.path)
  deepStrictEqual(HAIRDECK_FILES.filter((item) => !item.required).map((item) => item.out), ['prep.png'])
})

test('the hair settings: seed, steps and guidance, with their defaults and ranges', () => {
  deepStrictEqual(stageParams('hair').map((spec) => spec.name), ['seed', 'steps', 'cfg'])
  const plain = checkParams('hair', {})
  ok(plain.ok)
  deepStrictEqual(plain.ok && plain.params, { seed: '', steps: 50, cfg: 2 })
  ok(checkParams('hair', { seed: '7', steps: 10, cfg: 6 }).ok)
  ok(checkParams('hair', { steps: 100, cfg: 1 }).ok)
  // no picture to choose: the hair model reads the hair picture, the only picture with hair
  for (const wrong of [{ picture: 'body' }, { steps: 9 }, { steps: 101 }, { cfg: 0.5 }, { cfg: 6.5 }, { seed: 'x'.repeat(11) }, { hairstyle: 'bob' }]) {
    ok(!checkParams('hair', wrong).ok, JSON.stringify(wrong))
  }
  // the stage reads them itself: no anatomy op is sent any of them
  deepStrictEqual(opParams('hair', { seed: '', steps: 50, cfg: 2 }), {})
})

test('the hair rule: a character has hair when its design has a hair picture, and only that picture is read', () => {
  const portrait = file('portrait.png', 'portrait', 'image'), body = file('concept.png', 'concept', 'image'), rejected = file('rejected/hair.try1.png', 'rejected', 'image')
  const hair = file('hair.png', 'hair-picture', 'image')
  const chosen = hairPicture([rejected, body, portrait, hair])
  equal(chosen.file, hair)
  ok(/hair picture/.test(chosen.note))
  // the body picture and the portrait are bald and are never read for hair: a design without a hair picture is a bald character
  const bald = hairPicture([rejected, body, portrait])
  equal(bald.file, null)
  equal(bald.note, BALD_NOTE)
  equal(BALD_NOTE, 'The design has no hair picture (its brief describes no hair): nothing to make, the character is bald.')
  equal(hairPicture([file('hair.vision.json', 'hair-picture', 'data')]).file, null, 'only pictures count')
  equal(hairPicture([]).file, null)
})

test('the hair engine reads every argument the stage sends, and writes every file the stage keeps', () => {
  deepStrictEqual(hairArgs(7, 50, 2), { reference: 'reference.png', seed: 7, steps: 50, cfg: 2 })
  equal(HAIR_REFERENCE, 'reference.png')
  const engine = source('infrastructure/engines/hair/run.py')
  for (const key of Object.keys(hairArgs(1, 1, 1))) ok(new RegExp(`a\\.get\\('${key}'`).test(engine), `hair does not read "${key}"`)
  ok(engine.includes("main({'hair': hair})"), 'the engine has the hair tool')
  for (const item of HAIRDECK_FILES) ok(engine.includes(`{OUT}/${item.out}'`), `hair does not write ${item.out}`)
  deepStrictEqual(WEIGHTS.hair, ['people-hair'])
  const manifest = JSON.parse(source('infrastructure/configuration/models/comfyui.json'))
  ok(Array.isArray(manifest.stages['people-hair']), 'models/comfyui.json has the hair model\'s files')
})

test('the engine\'s numbers become the run\'s, and at least one card must be drawn', () => {
  const measured = hairMeasures({ metrics: { cards: 120, chains: 18, coloured: true, seed: 7, steps: 50, cfg: 2, seconds: 41.2, vramPeakGb: 9.5, status: 'ok' } }, 7)
  deepStrictEqual(measured.metrics.map((metric) => [metric.id, metric.value, metric.unit, metric.group]), [
    ['seed', 7, '', 'hair'], ['cards', 120, '', 'hair'], ['chains', 18, '', 'hair'], ['coloured', 1, '', 'hair'], ['seconds', 41.2, 's', 'hair'], ['vramPeakGb', 9.5, 'GB', 'hair'],
  ])
  deepStrictEqual(measured.gates.map((gate) => [gate.id, gate.label, gate.ok, gate.value, gate.limit, gate.comparison]), [['cards', 'Hair cards drawn', true, 120, 1, '>=']])
  const none = hairMeasures({ metrics: { cards: 0 } }, 1)
  equal(none.gates[0]!.ok, false)
  const silent = hairMeasures({}, 1)
  deepStrictEqual(silent.metrics.map((metric) => metric.id), ['seed'], 'nothing said is nothing shown')
  equal(silent.gates[0]!.ok, false, 'no card count is no card')
})

test('the viewer\'s hair: the skin\'s before paint, the painted at paint, the hair stage\'s fitted hair from the hair stage on', () => {
  let made = character()
  made = withRun(made, run('skin', 'k1', { files: [file('skin.glb', 'skin', 'mesh', 'skin'), file('hair.glb', 'hair', 'mesh', 'hair')] }))
  const hairOf = (stage: StageId, own: Run | null) => layerSources(made, stage, own).find((source) => source.layer === 'hair')
  equal(hairOf('paint', null)?.path, 'hair.glb')
  made = withRun(made, run('paint', 'p1', { files: [file('painted.glb', 'painted', 'mesh', 'paint'), file('hair.painted.glb', 'hair-painted', 'mesh', 'hair')] }))
  equal(hairOf('paint', made.stages.paint.runs[0]!)?.path, 'hair.painted.glb')
  // a hair run with only what the model drew has no hair layer: the painted hair stands
  const drawn = run('hair', 'h1', { files: [file('hairdeck/head.glb', 'hair-proxy'), file('hairdeck/prep.png', 'hair-preview', 'image')] })
  made = withRun(made, drawn)
  equal(hairOf('hair', drawn)?.path, 'hair.painted.glb')
  equal(hairOf('rig', null)?.stage, 'paint')
  // the fitted hair wins at the hair stage and after it, never before it
  const fitted = run('hair', 'h2', { files: [file('hair.cards.glb', 'hair-fitted', 'mesh', 'hair'), file('hair.rig.json', 'hair-chains', 'data')] })
  made = withRun(made, fitted)
  deepStrictEqual([hairOf('hair', fitted)?.path, hairOf('hair', fitted)?.own], ['hair.cards.glb', true])
  deepStrictEqual([hairOf('rig', null)?.stage, hairOf('rig', null)?.path], ['hair', 'hair.cards.glb'])
  equal(hairOf('paint', made.stages.paint.runs[0]!)?.path, 'hair.painted.glb')
  equal(hairOf('skin', made.stages.skin.runs[0]!)?.path, 'hair.glb')
  // the rigged character carries its hair inside
  ok(!layerSources(made, 'rig', run('rig', 'r1', { files: [file('character.glb', 'character', 'mesh', 'character')] })).some((source) => source.layer === 'hair'))
  // at the hair stage the fitted hair shows on the painted head, in colour
  deepStrictEqual([...defaultVisible(layerSources(made, 'hair', fitted), 'hair')].sort(), ['hair', 'paint'])
  deepStrictEqual([...defaultVisible(layerSources(made, 'paint', made.stages.paint.runs[0]!), 'paint')].sort(), ['hair', 'paint'])
  equal(defaultShading('hair'), 'color')
})

test('the hair stage\'s centre: fitted hair in 3D, else what the model drew, else why nothing was made', () => {
  equal(hairShown(null).kind, 'none')
  equal(hairShown(run('hair', 'h', { files: [file('hair.cards.glb', 'hair-fitted', 'mesh', 'hair'), file('hairdeck/head.glb', 'hair-proxy')] })).kind, 'fitted')
  const drawn = hairShown(run('hair', 'h', { files: [file('hairdeck/head.glb', 'hair-proxy'), file('hairdeck/prep.png', 'hair-preview', 'image')] }))
  deepStrictEqual(drawn.kind === 'drawn' && [drawn.proxy?.path, drawn.preview?.path], ['hairdeck/head.glb', 'hairdeck/prep.png'])
  const step = { id: 's', label: 'Reading the head', lane: 'app' as const, status: 'done' as const, startedAt: 1, endedAt: 2, progress: null, note: BALD_NOTE, jobId: null, log: [], error: null }
  deepStrictEqual(hairShown(run('hair', 'h', { steps: [step] })), { kind: 'nothing', note: BALD_NOTE })
  equal(hairShown(run('hair', 'h', { status: 'running', endedAt: null, steps: [{ ...step, status: 'running', note: '' }] })).kind, 'none', 'still working')
  equal(hairShown(run('hair', 'h', { status: 'failed' })).kind, 'none')
})

test('the rig is sent the fitted hair and its chains when the picked hair run has both, else no hair at all', () => {
  deepStrictEqual(rigHairInputs(null), [], 'no hair run')
  deepStrictEqual(rigHairInputs([]), [], 'a bald hair run')
  deepStrictEqual(rigHairInputs([{ role: 'hair-proxy' }, { role: 'hair-cards' }]), [], 'drawn, not fitted')
  deepStrictEqual(rigHairInputs([{ role: 'hair-fitted' }]), [], 'cards without chains')
  deepStrictEqual(rigHairInputs([{ role: 'hair-fitted' }, { role: 'hair-chains' }]), [
    { name: 'hair.cards.glb', stage: 'hair', role: 'hair-fitted' }, { name: 'hair.rig.json', stage: 'hair', role: 'hair-chains' },
  ])
  // the sculpt's own lump is never sent as the character's hair
  ok(!JSON.stringify([rigHairInputs(null), rigHairInputs([{ role: 'hair-fitted' }, { role: 'hair-chains' }])]).includes('painted'))
})

test('the fit reads the run\'s own drawing and the head it goes on, under the names the op reads', () => {
  // the drawing's files are among what the engine step keeps, and the op's input names are grow_hair's own
  const kept = new Set(HAIRDECK_FILES.map((file) => file.path))
  ok(HAIR_FIT_FILES.every((file) => kept.has(file.path)))
  const op = source('infrastructure/anatomy/anatomy/ops/grow_hair.py')
  for (const name of [...HAIR_FIT_FILES.map((file) => file.name), ...HAIR_FIT_INPUTS.map((input) => input.name)]) ok(op.includes(name), `${name} is an input of grow_hair`)
  // every upstream stage the fit reads from is one the hair stage is made from, and only the sculpt's hair may be missing
  ok(HAIR_FIT_INPUTS.every((input) => UPSTREAM.hair.includes(input.stage)))
  // the head the hair goes on is bare: nothing of a sculpt's hair is an input
  deepStrictEqual(HAIR_FIT_INPUTS.filter((input) => input.optional).map((input) => input.name), ['skin.fine.npz'])
  ok(!HAIR_FIT_INPUTS.some((input) => input.name === 'sculpt-hair.glb'))
  // what the op writes is what the viewer and the rig read
  equal(fileInfo('hair.cards.glb').role, 'hair-fitted')
  equal(fileInfo('hair.cards.glb').layer, 'hair')
  equal(fileInfo('hair.rig.json').role, 'hair-chains')
})

test('Bit looks at the hair stage\'s contact sheet once it has one, else what the hair model saw and drew', () => {
  equal(lookFile(run('hair', 'h', { files: [file('hairdeck/head.glb', 'hair-proxy'), file('hairdeck/prep.png', 'hair-preview', 'image')] })).path, 'hairdeck/prep.png')
  equal(lookFile(run('hair', 'h', { files: [file('hairdeck/prep.png', 'hair-preview', 'image'), file('look.png', 'look', 'image')] })).path, 'look.png')
})

test('a design with no hair picture is a bald character: one step that says so, no files, no engine job', async () => {
  const { hair } = await import('../../src/plugins/characters/server/stages/hair.ts')
  // the body picture and the portrait are bald and are not read for hair; a sculpt's own hair is never asked for either
  const design = run('design', 'd1', { files: [file('concept.png', 'concept', 'image'), file('portrait.png', 'portrait', 'image')] })
  const steps: { label: string; note: string | undefined }[] = []
  const written: string[] = []
  const handle = (label: string): StepHandle => {
    const entry = { label, note: undefined as string | undefined }
    steps.push(entry)
    return { progress() {}, log() {}, job() { throw new Error('no job may start') }, preview() {}, done(note) { entry.note = note } }
  }
  const context = {
    character: withRun(character(), design), run: run('hair', 'h1', { status: 'running' }), params: { seed: '', steps: 50, cfg: 2 },
    workspaceId: 'ws', by: 'user', signal: new AbortController().signal,
    upstream(stage: StageId) {
      if (stage !== 'design') throw new Error(`read ${stage}`)
      return { run: design, read: () => Promise.reject(new Error('no read')), file: () => { throw new Error('no file') } }
    },
    madeFrom: () => null,
    write: (item: { path: string }) => { written.push(item.path); return Promise.reject(new Error('no write')) },
    writeLive: () => Promise.reject(new Error('no live write')),
    step: (label: string) => handle(label),
  } as unknown as StageContext
  deepStrictEqual(await hair(context), { metrics: [], gates: [] })
  deepStrictEqual(steps, [{ label: 'Gathering the picture', note: BALD_NOTE }])
  deepStrictEqual(written, [])
})
