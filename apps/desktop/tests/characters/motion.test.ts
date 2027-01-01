import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, rejects, throws } from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import type { StageContext } from '../../src/plugins/characters/contracts/runner.ts'
import { type Character, CHARACTER_STAGES, type Json, type Run, type RunFile, type StageId, STAGE_LABELS, STAGES, UPSTREAM } from '../../src/plugins/characters/contracts/types.ts'
import { newCharacter } from '../../src/plugins/characters/domain/character.ts'
import { fileInfo, runFileOf } from '../../src/plugins/characters/domain/files.ts'
import {
  clipWords, engineForMotion, h3Action, H3_FIXED_WORDS, h3Request, isVideoPath, MOTION_ENGINES, MOTION_FILES, MOTION_WORDS_MAX, motionMeasures, motionPrompt, motionProblem, motionSource, PROTO_FILES,
} from '../../src/plugins/characters/domain/motion.ts'
import { engineFailure } from '../../src/plugins/characters/domain/errors.ts'
import { FILM_EVERY, FILM_SCHEMA, filmPoints, filmRead } from '../../src/plugins/characters/domain/film.ts'
import { checkParams, stageParams } from '../../src/plugins/characters/domain/params.ts'
import { runAllPlan } from '../../src/plugins/characters/domain/view.ts'
import { delightArgs, ENGINE_RIG, flowhmrArgs, gemxArgs, kimodoArgs, MOTION_VIDEO, normalsArgs, protoArgs, STAGES as WEIGHTS } from '../../src/plugins/characters/server/gen/args.ts'
import '../../src/plugins/characters/server/gen/params.ts'
import { anatomyBackend } from '../../src/plugins/characters/server/stages/grow.ts'
import { motion, motionBackend } from '../../src/plugins/characters/server/stages/motion.ts'
import { settingsOf, settingsWords } from '../../src/plugins/characters/server/agent/words.ts'

/** The motion stage: its place after the rig, its settings, the engines' arguments, the stage's steps against a fake worker and a fake engine. */

const ROOT = new URL('../../../../', import.meta.url)
const source = (path: string) => readFileSync(new URL(path, ROOT), 'utf8')
const bytes = (text: string) => new TextEncoder().encode(text)
const entry = (name: string, role?: string): RunFile => ({ ...runFileOf(name), ...role ? { role } : {}, bytes: 1 })

test('motion is the tenth stage, after the rig, which it reads; Run all and the chain that makes a character end at the rig', () => {
  equal(STAGES.at(-1), 'motion')
  equal(STAGE_LABELS.motion, 'Motion')
  deepStrictEqual(UPSTREAM.motion, ['rig'])
  deepStrictEqual([...CHARACTER_STAGES], ['design', 'views', 'sculpt', 'skeleton', 'flesh', 'skin', 'paint', 'hair', 'rig'])
  const made = newCharacter('c', 'Yuki', { description: 'a tall woman' }, 1)
  const done = (stage: StageId): Run => ({
    id: `${stage}1`, stage, status: 'done', by: 'user', createdAt: 1, startedAt: 1, endedAt: 2, params: {}, from: stage === 'skin' ? { flesh: 'flesh1' } : {}, steps: [], files: [], metrics: [], gates: [], error: null,
  })
  let stages = made.stages
  for (const stage of CHARACTER_STAGES) stages = { ...stages, [stage]: { runs: [done(stage)], picked: `${stage}1` } }
  // every stage up to the rig is done and the motion is not: there is nothing for Run all to do
  deepStrictEqual(runAllPlan({ ...made, stages }), { from: null, reason: 'Every stage is done' })
})

test('the motion is made from words or a video, not both and not neither, and its prompt is in Kimodo\'s phrasing', () => {
  equal(motionPrompt('walks forward and waves with the right hand'), 'A person walks forward and waves with the right hand.')
  equal(motionPrompt('  A person  sits down slowly!  '), 'A person sits down slowly.')
  equal(motionPrompt('the woman raises both arms. '), 'A person raises both arms.')
  equal(motionPrompt('Jumps twice'), 'A person jumps twice.')
  equal(motionPrompt('   '), '')
  const words = motionSource({ words: 'walks forward', seconds: 6, loop: true, inPlace: false, video: '' })
  deepStrictEqual(words, { kind: 'words', words: 'walks forward', prompt: 'A person walks forward.', seconds: 6, loop: true, inPlace: false, physicsPolish: false })
  deepStrictEqual(motionSource({ words: 'idles', physicsPolish: true }), { kind: 'words', words: 'idles', prompt: 'A person idles.', seconds: 5, loop: false, inPlace: true, physicsPolish: true })
  deepStrictEqual(motionSource({ video: 'video/scratch/s1/takes/t1/clip.mp4' }), { kind: 'video', video: 'video/scratch/s1/takes/t1/clip.mp4', mocap: 'gemx' })
  deepStrictEqual(motionSource({ video: 'video/scratch/s1/takes/t1/clip.mp4', mocap: 'flowhmr' }), { kind: 'video', video: 'video/scratch/s1/takes/t1/clip.mp4', mocap: 'flowhmr' })
  throws(() => motionSource({}), /Say what the character does/)
  throws(() => motionSource({ words: 'walks', video: 'video/a/b.mp4' }), /words or a video, not both/)
  throws(() => motionSource({ video: 'characters/c1/rig/r1/character.glb' }), /video area/)
  throws(() => motionSource({ video: 'video/a/b.mp4', physicsPolish: true }), /ProtoMotions 3/)
  throws(() => motionSource({ words: 'x'.repeat(MOTION_WORDS_MAX + 1) }), /at most 600/)
  for (const path of ['video/scratch/s/media/m/file.webm', 'video/a/b/c.MOV']) ok(isVideoPath(path), path)
  for (const path of ['video/../secrets.mp4', 'images/a.mp4', 'video/a.png', 'video/a b/../c.mp4', '/video/a.mp4', 'video/']) ok(!isVideoPath(path), path)
  equal(clipWords(words), 'walks forward')
  equal(clipWords({ kind: 'video', video: 'video/scratch/s/takes/t/clip.mp4', mocap: 'gemx' }), 'clip')
  equal(motionProblem({ words: 'walks', video: 'video/a.mp4' })?.startsWith('Give words or a video'), true)
  equal(motionProblem({ words: 'walks' }), null)
})

test('the motion settings: each is read by the stage, checked together, and Bit names them as run_stage(stage="motion", settings=…)', () => {
  deepStrictEqual(stageParams('motion').map((spec) => spec.name), ['words', 'from', 'mocap', 'seconds', 'loop', 'inPlace', 'physicsPolish', 'seed', 'video'])
  const ok1 = checkParams('motion', { words: 'walks forward and waves with the right hand', seconds: 6 })
  ok(ok1.ok && ok1.params.seconds === 6 && ok1.params.loop === false && ok1.params.inPlace === true && ok1.params.mocap === 'gemx' && ok1.params.physicsPolish === false)
  const both = checkParams('motion', { words: 'walks', video: 'video/a.mp4' })
  ok(!both.ok && both.errors.some((error) => /not both/.test(error)))
  const none = checkParams('motion', {})
  ok(!none.ok && none.errors.some((error) => /Say what the character does/.test(error)))
  const range = checkParams('motion', { words: 'walks', seconds: 99 })
  ok(!range.ok && range.errors.length === 1, 'a setting out of its range is said alone, not with the whole-settings rule')
  ok(!checkParams('motion', { words: 'walks', speed: 2 }).ok)
  // Bit's plain values: a number as text is a number
  deepStrictEqual(settingsOf('motion', { words: 'walks forward', seconds: '6', loop: 'true' }), { words: 'walks forward', seconds: 6, loop: true })
  ok(settingsWords().includes('- motion.words: text up to 600 characters'))
  ok(settingsWords().includes('- motion.seconds: number 1 to 30, default 5.'))
})

test('the engines read every argument the stage sends, write every file the stage keeps, and have their models', () => {
  deepStrictEqual(kimodoArgs({ prompt: 'A person walks.', seconds: 6, seed: 7, loop: false, inPlace: true }), { rig: 'rig.glb', prompt: 'A person walks.', seconds: 6, seed: 7, levelGaze: true })
  deepStrictEqual(kimodoArgs({ prompt: 'A person walks.', seconds: 6, seed: 7, loop: true, inPlace: false }), { rig: 'rig.glb', prompt: 'A person walks.', seconds: 6, seed: 7, levelGaze: true, loop: true, inPlace: false })
  deepStrictEqual(flowhmrArgs(3), { rig: 'rig.glb', video: 'video.mp4', seed: 3 })
  deepStrictEqual(gemxArgs(3, true), { rig: 'rig.glb', video: 'video.mp4', seed: 3, staticCamera: true })
  deepStrictEqual(protoArgs(3), { rig: 'rig.glb', soma: 'soma.npz', seed: 3, steps: 25_000_000 })
  deepStrictEqual(protoArgs(3, { loop: true, seconds: 4, inPlace: true }), { rig: 'rig.glb', soma: 'soma.npz', seed: 3, steps: 25_000_000, loop: true, seconds: 4, inPlace: true })
  deepStrictEqual(delightArgs(['a.png']), { files: ['a.png'], strength: 0.65, resolution: 1024 })
  deepStrictEqual(normalsArgs(['portrait.png']), { files: ['portrait.png'], resolution: 1024, steps: 4, ensemble: 2 })
  const kimodo = source('infrastructure/engines/kimodo/run.py')
  for (const key of Object.keys(kimodoArgs({ prompt: 'p', seconds: 1, seed: 1, loop: true, inPlace: true }))) ok(new RegExp(`a\\.get\\('${key}'`).test(kimodo), `kimodo does not read "${key}"`)
  ok(kimodo.includes("main({'motion': motion, 'reclip': reclip})"), 'kimodo has the motion tool')
  const flowhmr = source('infrastructure/engines/flowhmr/run.py')
  for (const key of Object.keys(flowhmrArgs(1))) ok(new RegExp(`a\\.get\\('${key}'`).test(flowhmr), `flowhmr does not read "${key}"`)
  ok(flowhmr.includes("main({'mocap': mocap})"), 'flowhmr has the mocap tool')
  const gemx = source('infrastructure/engines/gemx/run.py')
  for (const key of Object.keys(gemxArgs(1, true))) ok(new RegExp(`a\\.get\\('${key}'`).test(gemx), `gemx does not read "${key}"`)
  ok(gemx.includes("main({'mocap': mocap})"), 'gemx has the mocap tool')
  const proto = source('infrastructure/engines/proto/run.py')
  for (const key of Object.keys(protoArgs(1, { loop: true, seconds: 4, inPlace: true }))) ok(new RegExp(`a\\.get\\('${key}'`).test(proto), `proto does not read "${key}"`)
  ok(proto.includes("main({'polish': polish})"), 'proto has the polish tool')
  const delight = source('infrastructure/engines/delight/run.py')
  for (const key of Object.keys(delightArgs(['a.png']))) ok(new RegExp(`a\\.get\\('${key}'`).test(delight), `delight does not read "${key}"`)
  for (const key of Object.keys(normalsArgs(['portrait.png']))) ok(new RegExp(`a\\.get\\('${key}'`).test(delight), `delight/normal does not read "${key}"`)
  ok(delight.includes("main({'delight': delight, 'normal': normal})"), 'delight has delight and normal tools')
  for (const item of MOTION_FILES.words) ok(kimodo.includes(`'${item.out}'`), `kimodo does not write ${item.out}`)
  for (const item of MOTION_FILES.video) ok(flowhmr.includes(`'${item.out}'`) || flowhmr.includes(`'${item.out.replace('.', '-original.')}'`) || /motion/.test(item.out), `flowhmr does not write ${item.out}`)
  for (const item of PROTO_FILES) ok(proto.includes(item.out), `proto does not write ${item.out}`)
  deepStrictEqual([ENGINE_RIG, MOTION_VIDEO], ['rig.glb', 'video.mp4'])
  deepStrictEqual([MOTION_ENGINES.words.engine, MOTION_ENGINES.words.tool, MOTION_ENGINES.gemx.engine, MOTION_ENGINES.gemx.tool, MOTION_ENGINES.flowhmr.engine, MOTION_ENGINES.proto.engine], ['kimodo', 'motion', 'gemx', 'mocap', 'flowhmr', 'proto'])
  equal(engineForMotion({ kind: 'video', video: 'video/a.mp4', mocap: 'gemx' }).engine, 'gemx')
  equal(engineForMotion({ kind: 'video', video: 'video/a.mp4', mocap: 'flowhmr' }).engine, 'flowhmr')
  const manifest = JSON.parse(source('infrastructure/configuration/models/comfyui.json'))
  for (const stage of [...WEIGHTS.kimodo, ...WEIGHTS.gemx, ...WEIGHTS.flowhmr, ...WEIGHTS.proto, ...WEIGHTS.delight, ...WEIGHTS.normals]) ok(Array.isArray(manifest.stages[stage]), `models/comfyui.json has ${stage}`)
})

test('the files the stage keeps have roles of their own, and the engine\'s are kept apart from the op\'s', () => {
  const table: [string, string, string][] = [
    ['rig.glb', 'engine-rig', 'mesh'], ['rig.json', 'engine-rig-map', 'data'], ['engine/clip.glb', 'engine-clip', 'mesh'], ['engine/curves.json', 'engine-curves', 'data'],
    ['engine/soma.npz', 'engine-source', 'data'], ['engine/motion.npz', 'engine-source', 'data'], ['engine/motion.json', 'engine-source-facts', 'data'], ['motion.json', 'motion', 'data'],
    ['character.glb', 'character', 'mesh'], ['look.png', 'look', 'image'], ['motion.metrics.json', 'metrics', 'data'], ['engine-rig.metrics.json', 'metrics', 'data'],
  ]
  for (const [path, role, kind] of table) {
    equal(fileInfo(path).role, role, path)
    equal(fileInfo(path).kind, kind, path)
    equal(fileInfo(path).layer, path === 'character.glb' ? 'character' : null, path)
  }
  // the engine never writes a file the op's names would shadow in the run
  const flat = new Set(['rig.glb', 'rig.json', 'motion.json', 'character.glb', 'look.png'])
  for (const item of [...MOTION_FILES.words, ...MOTION_FILES.video]) ok(!flat.has(item.path), item.path)
})

test('the engine\'s numbers become the run\'s and the motion must be at least half a second', () => {
  const measured = motionMeasures({ metrics: { frames: 150, fps: 30, seconds: 5, generateSeconds: 61.2, loadSeconds: 40.1, vramPeakMiB: 14200, footSlide: 0.004, armFrames: 3, status: 'x' } }, 9)
  deepStrictEqual(measured.metrics.map((metric) => [metric.id, metric.value, metric.group]), [
    ['seed', 9, 'engine'], ['engineFrames', 150, 'engine'], ['engineSeconds', 5, 'engine'], ['engineGenerateSeconds', 61.2, 'engine'], ['engineLoadSeconds', 40.1, 'engine'],
    ['engineVramMiB', 14200, 'engine'], ['engineSlide', 0.004, 'engine'], ['engineArmFrames', 3, 'engine'],
  ])
  deepStrictEqual(measured.gates.map((gate) => [gate.id, gate.ok, gate.value, gate.limit]), [['engineMotion', true, 150, 15]])
  equal(motionMeasures({ metrics: { frames: 4 } }, 1).gates[0]!.ok, false)
  equal(motionMeasures({}, 1).gates[0]!.ok, false, 'no frame count is no motion')
})

// ---- the stage, against a fake worker and a fake engine ---------------------------------------------------------------------------

function fakeContext(params: Record<string, Json>, hair: boolean) {
  const steps: { label: string; lane: string; note: string; logs: string[] }[] = []
  const written = new Map<string, Uint8Array>()
  const rigRun: Run = { id: 'rig-run', stage: 'rig', status: 'done', by: 'user', createdAt: 1, startedAt: 1, endedAt: 2, params: {}, from: { hair: 'hair-run' }, steps: [], files: [entry('character.glb')], metrics: [], gates: [], error: null }
  const hairRun: Run = { ...rigRun, id: 'hair-run', stage: 'hair', from: {}, files: hair ? [entry('hair.cards.glb'), entry('hair.rig.json')] : [] }
  const character: Character = newCharacter('c1', 'Yuki', {}, 1)
  const reads: string[] = []
  const context: StageContext = {
    character, run: { ...rigRun, id: 'motion-run', stage: 'motion', status: 'running', params, from: { rig: 'rig-run' } }, params, workspaceId: 'ws', by: 'user', signal: new AbortController().signal,
    upstream(above) {
      if (above !== 'rig') throw new Error(`The Motion stage does not read ${above}.`)
      return { run: rigRun, read: (path) => Promise.resolve(bytes(`rig:${path}`)), file(role) { const found = rigRun.files.findLast((item) => item.role === role); if (!found) throw new Error(`no ${role}`); return found } }
    },
    madeFrom(above, ...path) {
      if (above !== 'rig' || path[0] !== 'hair') throw new Error('not upstream')
      return { run: hairRun, read: (file) => { reads.push(file); return Promise.resolve(bytes(`hair:${file}`)) } }
    },
    workspaceFile: (path, max) => { reads.push(`workspace:${path}:${max}`); return Promise.resolve(bytes('video bytes')) },
    write: (file, content) => { written.set(file.path, content); return Promise.resolve({ ...file, bytes: content.byteLength }) },
    writeLive: () => Promise.resolve(),
    step(label, lane) {
      const record = { label, lane, note: '', logs: [] as string[] }
      steps.push(record)
      return { progress: () => {}, log: (line) => { record.logs.push(line) }, job: () => {}, preview: () => {}, done: (note) => { record.note = note ?? '' } }
    },
  }
  return { context, steps, written, reads }
}

const metricsFile = (name: string, ok: boolean) => bytes(JSON.stringify({
  metrics: [{ id: `${name}-m`, label: `${name} number`, value: 1, unit: 'mm', group: name }],
  gates: [{ id: `${name}-g`, label: `${name} check`, ok, value: ok ? 1 : 9, limit: 2, unit: 'mm', comparison: '<=', hint: 'Look at the motion.' }],
}))

/** What the fake video model is asked, and whether it fails. */
type H3Seen = { input: Parameters<typeof motionBackend.h3>[0]; hooks: Parameters<typeof motionBackend.h3>[1] }
let h3Error: Error | null = null
/** What the fake vision track finds in the film: a person at every sampled frame (or, set to 'off', vision turned off). */
let trackAnswer: 'person' | 'off' = 'person'
const keypoint = (name: string, x: number, y: number, score = 0.9) => ({ name, x, y, score })
const fakeResult = () => ({
  image: { width: 352, height: 608 },
  people: [{
    id: 0, score: 0.9, box: { x: 50, y: 20, width: 200, height: 560 }, object: null, face: null,
    body: [keypoint('nose', 176, 60), keypoint('left_wrist', 90, 250), keypoint('right_wrist', 260, 40, 0.4)],
    feet: [keypoint('left_big_toe', 150, 590)],
    hands: [{ side: 'right' as const, box: { x: 240, y: 10, width: 40, height: 50 }, score: 0.8, points: [keypoint('right_hand_wrist', 260, 40), keypoint('right_hand_middle_4', 262, 12), keypoint('right_hand_middle_2', 261, 28)] }],
  }],
}) as unknown as import('../../src/lib/vision/types.ts').VisionResult

type Call = { op: string; params: unknown; inputs: string[] }
type EngineCall = { engine: string; tool: string; args: unknown; inputs: string[]; label: string }

/** A fake worker and a fake engine for one test: every call is recorded; the engine writes `outputs` into a real folder the stage reads from. */
async function withBackends(answers: Record<string, Map<string, Uint8Array>>, engineAnswer: { files: Record<string, string>; result: unknown },
  body: (seen: { calls: Call[]; engines: EngineCall[]; weights: string[][]; h3: H3Seen[]; track: { fps: number; clipFps: number }[] }) => Promise<void>) {
  const seen = { calls: [] as Call[], engines: [] as EngineCall[], weights: [] as string[][], h3: [] as H3Seen[], track: [] as { fps: number; clipFps: number }[] }
  const real = { anatomy: { ...anatomyBackend }, motion: { ...motionBackend } }
  anatomyBackend.ensure = () => Promise.resolve()
  anatomyBackend.run = (input) => {
    seen.calls.push({ op: input.op, params: input.params, inputs: input.inputs.map((item) => item.name) })
    const files = answers[input.op]
    return files ? Promise.resolve({ result: {}, files }) : Promise.reject(new Error(`no answer for ${input.op}`))
  }
  motionBackend.h3 = (async (input: H3Seen['input'], hooks: H3Seen['hooks']) => {
    seen.h3.push({ input, hooks })
    hooks.progress('Sampling', { value: 2, max: 4 })
    if (h3Error) throw h3Error
    return { bytes: bytes('film bytes'), seconds: 124 / 24, recipe: { steps: 8 }, notes: ['a note'] }
  }) as unknown as typeof motionBackend.h3
  motionBackend.track = (async (_clip: Uint8Array, options: { fps: number; clipFps: number; progress?: (done: number, total: number) => void }) => {
    const frames = [0, 12, 24].map((frame) => ({ frame, at: frame / options.clipFps, luminance: 0.5,
      vision: trackAnswer === 'off' ? { version: 1 as const, state: 'unavailable' as const, at: 0, reason: 'Vision is turned off on this machine.' } : { version: 1 as const, state: 'ready' as const, at: 0, engine: 'take-check', result: fakeResult() } }))
    frames.forEach((_, index) => options.progress?.(index + 1, frames.length))
    seen.track.push({ fps: options.fps, clipFps: options.clipFps })
    return frames
  }) as unknown as typeof motionBackend.track
  motionBackend.weights = (_context, stages) => { seen.weights.push([...stages]); return Promise.resolve() }
  motionBackend.engine = (async (_context: unknown, call: { engine: string; tool: string; args: unknown; inputs: { name: string }[]; label: string }, use: (outcome: { out: string; result: Record<string, unknown>; card: string | null }) => Promise<unknown>) => {
    seen.engines.push({ engine: call.engine, tool: call.tool, args: call.args, inputs: call.inputs.map((item) => item.name), label: call.label })
    const out = await mkdtemp(join(tmpdir(), 'motion-test-'))
    try {
      for (const [name, text] of Object.entries(engineAnswer.files)) { await mkdir(dirname(join(out, name)), { recursive: true }); await writeFile(join(out, name), text) }
      return await use({ out, result: engineAnswer.result as Record<string, unknown>, card: null })
    } finally { await rm(out, { recursive: true, force: true }) }
  }) as unknown as typeof motionBackend.engine
  try { await body(seen) } finally { Object.assign(anatomyBackend, real.anatomy); Object.assign(motionBackend, real.motion) }
}

const PICTURE_FILES = new Map([['reference.png', bytes('png')], ['reference.json', bytes('{}')], ['reference.metrics.json', metricsFile('reference', true)]])
const RIG_FILES = new Map([['rig.glb', bytes('rig')], ['rig.json', bytes('{}')], ['engine-rig.metrics.json', metricsFile('rig', true)]])
const MOTION_FILES_OUT = (passes: boolean) => new Map([['character.glb', bytes('character')], ['motion.json', bytes('{}')], ['look.png', bytes('png')], ['motion.metrics.json', metricsFile('motion', passes)]])
const KIMODO = { files: { 'clip.glb': 'clip', 'curves.json': '{"fps":30}', 'soma.npz': 'soma' }, result: { metrics: { frames: 150, fps: 30, seconds: 5, generateSeconds: 60 } } }

test('words: the engines\' rig is made first, Kimodo is asked in its phrasing, its files are kept, and the motion is carried with the curves, the rig and the hair', async () => {
  const { context, steps, written, reads } = fakeContext({ words: 'walks forward and waves with the right hand', seconds: 6, loop: false, inPlace: true, seed: '12', video: '' }, true)
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, KIMODO, async (seen) => {
    const result = await motion(context)
    deepStrictEqual(seen.calls.map((call) => call.op), ['grow_motion_rig', 'grow_motion'])
    deepStrictEqual(seen.calls[0]!.inputs, ['character.glb'])
    deepStrictEqual(seen.calls[1]!.inputs, ['curves.json', 'rig.glb', 'hair.cards.glb', 'hair.rig.json', 'character.glb'])
    deepStrictEqual(seen.calls[1]!.params, { words: 'walks forward and waves with the right hand', source: 'words', seed: 12, seconds: 6, loop: false, inPlace: false })
    deepStrictEqual(seen.weights, [['people-kimodo']])
    deepStrictEqual(seen.engines, [{
      engine: 'kimodo', tool: 'motion', label: 'Making the motion from the words', inputs: ['rig.glb'],
      args: { rig: 'rig.glb', prompt: 'A person walks forward and waves with the right hand.', seconds: 6, seed: 12, levelGaze: true },
    }])
    ok(reads.includes('hair.cards.glb') && reads.includes('hair.rig.json'), 'the hair is the hair run the rig was made from')
    deepStrictEqual([...written.keys()].sort(), ['character.glb', 'engine-rig.metrics.json', 'engine/clip.glb', 'engine/curves.json', 'engine/soma.npz', 'look.png', 'motion.json', 'motion.metrics.json', 'rig.glb', 'rig.json'])
    equal(new TextDecoder().decode(written.get('engine/curves.json')), '{"fps":30}')
    // every part is a step, in order
    deepStrictEqual(steps.map((step) => step.label), [
      'Reading the settings', 'Gathering the hair',
      'Gathering the inputs', 'Starting the anatomy worker', 'Making the engines\' rig from this character', 'Keeping the results',
      'Keeping the motion',
      'Gathering the inputs', 'Starting the anatomy worker', 'Carrying the motion onto the character', 'Keeping the results',
    ], 'every part is a step, in the order it happens (the engine\'s own step and the weights\' are the fakes\' here)')
    ok(result.gates.every((gate) => gate.ok))
    deepStrictEqual(result.gates.map((gate) => gate.id), ['rig-g', 'engineMotion', 'motion-g'])
    ok(result.metrics.some((metric) => metric.id === 'engineFrames' && metric.value === 150))
  })
})

test('a cycle asks Kimodo for one seamless loop and the op for a cycle of at most eight seconds', async () => {
  const { context } = fakeContext({ words: 'A person walks in place', seconds: 12, loop: true, inPlace: true, seed: '', video: '' }, false)
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, KIMODO, async (seen) => {
    await motion(context)
    equal((seen.engines[0]!.args as { loop: boolean; inPlace: boolean; seconds: number }).loop, true)
    equal((seen.engines[0]!.args as { seconds: number }).seconds, 12)
    const drawn = (seen.calls[1]!.params as { seed: number }).seed
    equal(context.params.seed, String(drawn), 'the seed drawn for an empty one is written into the run\'s settings')
    deepStrictEqual(seen.calls[1]!.params, { words: 'A person walks in place', source: 'words', seed: drawn, seconds: 8, loop: true, inPlace: true })
    equal((seen.engines[0]!.args as { seed: number }).seed, drawn, 'and is the engine\'s')
    deepStrictEqual(seen.calls[1]!.inputs, ['curves.json', 'rig.glb', 'character.glb'], 'a character without hair is sent none')
    equal(typeof (seen.engines[0]!.args as { seed: number }).seed, 'number', 'an empty seed draws a new one')
  })
})

test('a video: it is read from the workspace, sent to GEM-X by default (or FlowHMR when chosen), and carried with no length asked for', async () => {
  const { context, reads } = fakeContext({ words: '', video: 'video/scratch/s1/takes/t1/clip.mp4', seconds: 5, loop: false, inPlace: true, seed: '4' }, true)
  const gemx = { files: { 'clip.glb': 'clip', 'curves.json': '{}' }, result: { metrics: { frames: 90, fps: 30, seconds: 3, runSeconds: 70 } } }
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, gemx, async (seen) => {
    const result = await motion(context)
    deepStrictEqual(seen.weights, [['people-gemx']])
    deepStrictEqual(seen.engines, [{ engine: 'gemx', tool: 'mocap', label: 'Following the video with GEM-X (body and fingers)', inputs: ['rig.glb', 'video.mp4'], args: { rig: 'rig.glb', video: 'video.mp4', seed: 4 } }])
    ok(reads.some((item) => item.startsWith('workspace:video/scratch/s1/takes/t1/clip.mp4:')))
    deepStrictEqual(seen.calls[1]!.params, { words: 'clip', source: 'video', seed: 4 })
    ok(result.gates.every((gate) => gate.ok))
  })
  const fh = fakeContext({ words: '', video: 'video/scratch/s1/takes/t1/clip.mp4', mocap: 'flowhmr', seconds: 5, loop: false, inPlace: true, seed: '4' }, true)
  const flowhmr = { files: { 'clip.glb': 'clip', 'curves.json': '{}', 'motion.npz': 'npz', 'motion.json': '{"model":"x"}' }, result: { metrics: { frames: 90, fps: 30, seconds: 3, runSeconds: 70 } } }
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, flowhmr, async (seen) => {
    await motion(fh.context)
    deepStrictEqual(seen.weights, [['people-flowhmr']])
    equal(seen.engines[0]!.engine, 'flowhmr')
  })
})

test('Kimodo with physicsPolish runs ProtoMotions 3 on soma.npz and feeds its polished curves to grow_motion', async () => {
  const { context, written } = fakeContext({ words: 'walks forward', seconds: 5, loop: false, inPlace: true, physicsPolish: true, seed: '8', video: '' }, false)
  const answers = { files: { 'clip.glb': 'clip', 'curves.json': '{"fps":30,"source":"polished"}', 'soma.npz': 'soma' }, result: { metrics: { frames: 150, fps: 30, seconds: 5, trackingError: 0.04, footSkateAfter: 0.01 } } }
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, answers, async (seen) => {
    const result = await motion(context)
    deepStrictEqual(seen.weights, [['people-kimodo'], ['people-proto']])
    deepStrictEqual(seen.engines.map((e) => [e.engine, e.tool]), [['kimodo', 'motion'], ['proto', 'polish']])
    ok(written.has('proto/curves.json') && written.has('proto/clip.glb'))
    ok(result.metrics.some((m) => m.id === 'protoErrorCm' && m.value === 4))
  })
})

test('settings that are not right stop the run at its first step; a motion that misses its check is still carried onto the character', async () => {
  const bad = fakeContext({ words: 'walks', video: 'video/a.mp4' }, false)
  await withBackends({}, KIMODO, async (seen) => {
    await rejects(() => motion(bad.context), /words or a video, not both/)
    equal(seen.calls.length, 0)
    equal(seen.engines.length, 0)
  })
  const { context, written } = fakeContext({ words: 'walks', seconds: 5, loop: false, inPlace: true, seed: '' }, false)
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, { files: { 'clip.glb': 'c', 'curves.json': '{}' }, result: { metrics: { frames: 3 } } }, async (seen) => {
    const result = await motion(context)
    deepStrictEqual(seen.calls.map((call) => call.op), ['grow_motion_rig', 'grow_motion'], 'a missed check of the engine\'s motion does not stop the stage')
    deepStrictEqual(result.gates.filter((gate) => !gate.ok).map((gate) => gate.id), ['engineMotion'])
    ok(written.has('engine/curves.json'), 'what the engine made stays')
  })
  const failing = fakeContext({ words: 'walks', seconds: 5, loop: false, inPlace: true, seed: '' }, false)
  await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(false) }, KIMODO, async () => {
    const result = await motion(failing.context)
    deepStrictEqual(result.gates.filter((gate) => !gate.ok).map((gate) => gate.id), ['motion-g'], 'a failed op check is the run\'s')
  })
})

test('the video model\'s words: the reference model, the character as the one subject, the user\'s action and the fixed words, on H3\'s grid', () => {
  deepStrictEqual(motionSource({ words: 'A person walks forward and waves.', from: 'video-model', seconds: 5 }), { kind: 'video-model', words: 'A person walks forward and waves.', seconds: 5, mocap: 'gemx' })
  equal(h3Action('A person walks forward and waves.'), 'walks forward and waves')
  equal(h3Action('Walks in a circle'), 'walks in a circle')
  const request = h3Request({ kind: 'video-model', words: 'walks forward and waves with the right hand', seconds: 5, mocap: 'gemx' }, 77)
  equal(request.clip.task, 'references')
  deepStrictEqual([request.clip.width, request.clip.height], [704, 1216])
  deepStrictEqual(request.clip.pictures.map((picture) => [picture.key, picture.name, picture.retention]), [['character', 'Character', 'fully_preserved']])
  equal(request.tuning.seed, 77)
  equal(request.tuning.refDetail, 'max')
  equal(request.prompt.includes('<Subject 1> walks forward and waves with the right hand. ' + H3_FIXED_WORDS), true, request.prompt)
  for (const need of ['One person only', 'whole body in frame', 'locked at chest height', 'plain mid-grey background', 'real time', 'no cuts', 'no speech']) ok(request.prompt.includes(need), need)
  equal((request.frames - 5) % 17, 0)
  equal(request.seconds, request.frames / 24)
  // a length outside what H3 renders is brought inside: 2 s is 4 s, 40 s is 15 s
  equal(h3Request({ kind: 'video-model', words: 'walks', seconds: 2, mocap: 'gemx' }, 1).clip.seconds, 4)
  equal(h3Request({ kind: 'video-model', words: 'walks', seconds: 40, mocap: 'gemx' }, 1).clip.seconds, 15)
  // what the video model cannot do is said in words: a cycle, a video path beside it
  throws(() => motionSource({ words: 'walks', from: 'video-model', loop: true }), /Kimodo/)
  throws(() => motionSource({ video: 'video/a.mp4', from: 'video-model' }), /makes its own video/)
  deepStrictEqual(motionSource({ video: 'video/a.mp4', from: 'kimodo' }), { kind: 'video', video: 'video/a.mp4', mocap: 'gemx' })
  const choice = stageParams('motion').find((spec) => spec.name === 'from')
  ok(choice?.type === 'choice' && choice.default === 'kimodo' && choice.choices.map((item) => item.value).join() === 'kimodo,video-model' && /about a minute/.test(choice.help) && /minutes/.test(choice.help))
  ok(settingsWords().includes('- motion.from: one of kimodo, video-model, default kimodo.'))
  deepStrictEqual(flowhmrArgs(3, true), { rig: 'rig.glb', video: 'video.mp4', seed: 3, staticCamera: true })
})

test('the video model: the character is drawn, H3 films her, the film goes to GEM-X with a static camera, and the motion is carried', async () => {
  h3Error = null
  const { context, steps, written } = fakeContext({ words: 'A person walks forward and waves', from: 'video-model', seconds: 5, loop: false, inPlace: true, seed: '9', video: '' }, true)
  await withBackends({ grow_motion_picture: PICTURE_FILES, grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, { files: { 'clip.glb': 'c', 'curves.json': '{"fps":30}' }, result: { metrics: { frames: 150, seconds: 5 } } }, async (seen) => {
    const result = await motion(context)
    deepStrictEqual(seen.calls.map((call) => call.op), ['grow_motion_picture', 'grow_motion_rig', 'grow_motion'])
    deepStrictEqual(seen.calls[0]!.params, { width: 704, height: 1216 })
    deepStrictEqual(seen.calls[0]!.inputs, ['character.glb'])
    equal(seen.h3.length, 1)
    const asked = seen.h3[0]!
    equal(asked.input.clip.task, 'references')
    deepStrictEqual(asked.input.clip.pictures.map((picture) => picture.key), ['character'])
    equal(new TextDecoder().decode(asked.input.media.character!.bytes), 'png', 'H3 is shown the picture the anatomy worker drew')
    equal(asked.input.media.character!.name, 'reference.png')
    equal(asked.input.tuning.seed, 9)
    ok(asked.input.prompt.includes('<Subject 1> walks forward and waves.') && asked.input.prompt.includes(H3_FIXED_WORDS))
    ok(asked.hooks.jobId.startsWith('motion-run.') && asked.hooks.workspaceId === 'ws')
    // GEM-X gets the film by default, with a static camera and the seed
    deepStrictEqual(seen.weights, [['people-gemx']])
    deepStrictEqual(seen.engines, [{
      engine: 'gemx', tool: 'mocap', label: 'Reading the film with GEM-X (body and fingers)', inputs: ['rig.glb', 'video.mp4'],
      args: { rig: 'rig.glb', video: 'video.mp4', seed: 9, staticCamera: true },
    }])
    deepStrictEqual(seen.calls[2]!.params, { words: 'A person walks forward and waves', source: 'video-model', seed: 9, seconds: 124 / 24 })
    // the film's body points: every 6th frame of the 24 a second film (four a second), read after H3 and before mocap, kept and sent to the carry
    deepStrictEqual(seen.track, [{ fps: 4, clipFps: 24 }])
    ok(seen.calls[2]!.inputs.includes('film.json') && written.has('h3/points.json'))
    const points = JSON.parse(new TextDecoder().decode(written.get('h3/points.json')))
    equal(points.schema, FILM_SCHEMA); equal(points.frames.length, 3); equal(points.width, 704)
    equal(steps.find((step) => step.label === 'Reading the film\'s body points')!.lane, 'vision')
    const order = steps.map((step) => step.label)
    ok(order.indexOf('Reading the film\'s body points') > order.indexOf('Keeping the video') && order.indexOf('Reading the film\'s body points') < order.indexOf('Making the engines\' rig from this character'), order.join(' | '))
    ok(result.gates.some((gate) => gate.id === 'filmBodyPoints' && gate.ok) && result.metrics.some((metric) => metric.id === 'filmFramesRead' && metric.value === 3))
    ok(['h3/clip.mp4', 'h3/request.json', 'reference.png', 'engine/curves.json', 'rig.glb'].every((path) => written.has(path)), [...written.keys()].join())
    equal(new TextDecoder().decode(written.get('h3/clip.mp4')), 'film bytes')
    const kept = JSON.parse(new TextDecoder().decode(written.get('h3/request.json')))
    equal(kept.seed, 9)
    ok(kept.prompt.includes(H3_FIXED_WORDS) && kept.recipe.steps === 8 && kept.notes[0] === 'a note')
    const labels = steps.map((step) => step.label)
    ok(labels.indexOf('Making the video with MiniMax H3') > labels.indexOf('Drawing the character as the video model will see her') && labels.indexOf('Making the video with MiniMax H3') < labels.indexOf('Making the engines\' rig from this character'), labels.join(' | '))
    equal(steps.find((step) => step.label === 'Making the video with MiniMax H3')!.lane, 'comfyui')
    ok(steps.find((step) => step.label === 'Making the video with MiniMax H3')!.logs.some((line) => line.startsWith('The prompt: ')), 'the prompt is in the step\'s log')
    ok(result.metrics.some((metric) => metric.id === 'h3Frames' && metric.value === 124) && result.gates.some((gate) => gate.id === 'reference-g'))
  })
})

test('a film vision cannot read is carried without its points, and the check for it is missed, in words', async () => {
  h3Error = null
  trackAnswer = 'off'
  try {
    const { context, steps, written } = fakeContext({ words: 'A person walks forward and waves', from: 'video-model', seconds: 5, loop: false, inPlace: true, seed: '9', video: '' }, true)
    await withBackends({ grow_motion_picture: PICTURE_FILES, grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, { files: { 'clip.glb': 'c', 'curves.json': '{"fps":30}', 'motion.npz': 'n' }, result: { metrics: { frames: 150, seconds: 5 } } }, async (seen) => {
      const result = await motion(context)
      ok(!seen.calls[2]!.inputs.includes('film.json') && !written.has('h3/points.json'))
      const gate = result.gates.find((item) => item.id === 'filmBodyPoints')!
      ok(!gate.ok && /no person found/.test(gate.hint), gate.hint)
      ok(steps.find((step) => step.label === 'Reading the film\'s body points')!.logs.some((line) => /turned off/.test(line)))
    })
  } finally { trackAnswer = 'person' }
})

test('the film\'s points: every 6th frame, in the film\'s pixels, one person, hand tips kept and a frame with no one listed', () => {
  equal(FILM_EVERY, 6)
  const doc = filmPoints([{ frame: 0, at: 0, result: fakeResult() }, { frame: 12, at: 0.5, result: null }, { frame: 24, at: 1, result: fakeResult() }], { width: 704, height: 1216, fps: 24 })
  equal(doc.frames.length, 2); deepStrictEqual(doc.missing, [12])
  deepStrictEqual(doc.frames[0]!.points.nose, [352, 120, 0.9])          // 352 × 2 and 608 × 2: put back on the film's grid
  deepStrictEqual(doc.frames[0]!.points.right_wrist, [520, 80, 0.4])    // low confidence is kept, with its score, for the fit to weigh
  ok('right_hand_middle_4' in doc.frames[0]!.points && 'right_hand_wrist' in doc.frames[0]!.points && !('right_hand_middle_2' in doc.frames[0]!.points))
  ok('left_big_toe' in doc.frames[0]!.points)
  const read = filmRead(doc)
  ok(!read.ok && Math.abs(read.share - 2 / 3) < 1e-9 && /no person found at frame 12/.test(read.sentence))
  ok(filmRead(filmPoints([{ frame: 0, at: 0, result: fakeResult() }], { width: 704, height: 1216, fps: 24 })).ok)
})

test('a video model that fails is a plain error: nothing after it runs, and a Kimodo run never touches it', async () => {
  h3Error = new Error('The video engine ran out of memory.')
  const failing = fakeContext({ words: 'walks', from: 'video-model', seconds: 5, seed: '1', video: '' }, false)
  try {
    await withBackends({ grow_motion_picture: PICTURE_FILES, grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, KIMODO, async (seen) => {
      await rejects(() => motion(failing.context), /The video engine ran out of memory\./)
      deepStrictEqual(seen.calls.map((call) => call.op), ['grow_motion_picture'], 'only the picture was made')
      equal(seen.engines.length, 0)
      equal(failing.written.has('h3/clip.mp4'), false)
    })
    h3Error = null
    const kimodo = fakeContext({ words: 'walks', seconds: 5, seed: '1', video: '' }, false)
    await withBackends({ grow_motion_rig: RIG_FILES, grow_motion: MOTION_FILES_OUT(true) }, KIMODO, async (seen) => {
      await motion(kimodo.context)
      equal(seen.h3.length, 0)
      equal(seen.calls.some((call) => call.op === 'grow_motion_picture'), false)
    })
  } finally { h3Error = null }
})

test('an engine that fails is read as its last meaningful line, its banner kept for the step\'s log', () => {
  const banner = [
    'ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021 the FFmpeg developers', '  built with gcc 11 (Ubuntu 11.2.0-19ubuntu1)', '  configuration: --prefix=/usr --enable-gpl',
    '  libavutil      56. 70.100 / 56. 70.100', '  libavcodec     58.134.100 / 58.134.100', "Unrecognized option 'fps_mode'.", "Error splitting the argument list: Option not found",
  ].join('\n')
  const failed = engineFailure('flowhmr', `${banner}. Retained job run-1.abc at /data/jobs/run-1-abc.`)
  equal(failed.message, "Unrecognized option 'fps_mode'.")
  ok(failed.log.includes('ffmpeg version 4.4.2') && failed.log.includes("Unrecognized option 'fps_mode'"), 'the whole text is kept for the log')
  ok(!failed.message.includes('configuration') && !failed.message.includes('Retained'))
  equal(engineFailure('kimodo', 'The prompt is empty: say the motion in words. Retained job r.1 at /x.').message, 'The prompt is empty: say the motion in words.', 'a sentence is shown as it is')
  equal(engineFailure('hair', "Unrecognized option 'fps_mode'").message, "The hair engine stopped: Unrecognized option 'fps_mode'.")
  equal(engineFailure('hair', '  \n ').message, 'The hair engine stopped without saying why.')
  equal(engineFailure('kimodo', 'Traceback (most recent call last):\n  File "run.py", line 3, in <module>\nCUDA out of memory').message, 'The kimodo engine stopped: CUDA out of memory.')
})
