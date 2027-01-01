import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, rejects } from 'node:assert/strict'
import type { StageContext } from '../../src/plugins/characters/contracts/runner.ts'
import { type Character, type Run, type RunFile, type StageId, STAGES, UPSTREAM } from '../../src/plugins/characters/contracts/types.ts'
import { newCharacter } from '../../src/plugins/characters/domain/character.ts'
import { fileInfo, runFileOf } from '../../src/plugins/characters/domain/files.ts'
import { anatomyBackend } from '../../src/plugins/characters/server/stages/grow.ts'
import { flesh } from '../../src/plugins/characters/server/stages/flesh.ts'
import { paint, paintBackend } from '../../src/plugins/characters/server/stages/paint.ts'
import { skin } from '../../src/plugins/characters/server/stages/skin.ts'
import { facePictures } from '../../src/plugins/characters/server/stages/points.ts'

/** The flesh and skin stages against a fake anatomy worker: which ops run in which order, with which inputs, and what they keep. */

const bytes = (text: string) => new TextEncoder().encode(text)
const metricsFor = (name: string, ok: boolean) => bytes(JSON.stringify({
  metrics: [{ id: `${name}-m`, label: `${name} number`, value: 1, unit: 'mm', group: name }],
  gates: [{ id: `${name}-g`, label: `${name} check`, ok, value: ok ? 1 : 9, limit: 2, unit: 'mm', comparison: '<=', hint: 'Look at the sculpt.' }],
}))

type Call = { op: string; params: unknown; inputs: string[] }

/** A context whose upstream runs hold the given files (by role); it records the steps and writes the stage makes. */
function fakeContext(stage: StageId, upstream: Partial<Record<StageId, RunFile[]>>, params: Record<string, number | boolean> = {}) {
  const files = (list: RunFile[] | undefined) => list ?? []
  const roleFiles = (stageId: StageId) => files(upstream[stageId]).map((file) => ({ ...file }))
  const steps: { label: string; lane: string; note: string; logs: string[] }[] = []
  const written = new Map<string, Uint8Array>()
  const character: Character = newCharacter('c1', 'Yuki', {}, 1)
  const run: Run = {
    id: 'r1', stage, status: 'running', by: 'user', createdAt: 1, startedAt: 1, endedAt: null, params: {}, from: {}, steps: [], files: [], metrics: [], gates: [], error: null,
  }
  const context: StageContext = {
    character, run: { ...run, params }, params, workspaceId: 'ws', by: 'user', signal: new AbortController().signal,
    upstream(above) {
      if (!(UPSTREAM[stage] as readonly string[]).includes(above)) throw new Error(`The ${stage} stage does not read ${above}.`)
      return {
        run: { ...run, id: `${above}-run`, stage: above, files: roleFiles(above).map((file) => ({ ...file })) },
        read: (path) => Promise.resolve(bytes(`${above}:${path}`)),
        file(role) {
          const found = roleFiles(above).findLast((file) => file.role === role)
          if (!found) throw new Error(`The picked ${above} run has no ${role} file.`)
          return found
        },
      }
    },
    madeFrom: () => null,
    workspaceFile: () => Promise.reject(new Error('no workspace file')),
    write: (file, content) => { written.set(file.path, content); return Promise.resolve({ ...file, bytes: content.byteLength }) },
    writeLive: () => Promise.resolve(),
    step(label, lane) {
      const record = { label, lane, note: '', logs: [] as string[] }
      steps.push(record)
      return { progress: () => {}, log: (line) => { record.logs.push(line) }, job: () => {}, preview: () => {}, done: (note) => { record.note = note ?? '' } }
    },
  }
  return { context, steps, written }
}

const entry = (name: string): RunFile => ({ ...runFileOf(name), bytes: 1 })
const SKELETON = [entry('fit.json'), entry('landmarks.json'), entry('skeleton.json')]
const FLESH_RUN = [entry('body.npz'), entry('body.glb'), entry('fat.glb'), entry('muscles.glb'), entry('bones.glb'), entry('layers.glb')]

/** Puts a fake worker in place for one test: `answers` gives each op's files; every call is recorded. */
async function withWorker(answers: Record<string, Map<string, Uint8Array>>, body: (calls: Call[]) => Promise<void>) {
  const calls: Call[] = []
  const real = { ...anatomyBackend }
  anatomyBackend.ensure = () => Promise.resolve()
  anatomyBackend.run = (input) => {
    calls.push({ op: input.op, params: input.params, inputs: input.inputs.map((item) => item.name) })
    const files = answers[input.op]
    if (!files) return Promise.reject(new Error(`no answer for ${input.op}`))
    return Promise.resolve({ result: {}, files })
  }
  try { await body(calls) } finally { Object.assign(anatomyBackend, real) }
}

const bodyFiles = (passes: boolean) => new Map([['body.npz', bytes('npz')], ['body.glb', bytes('glb')], ['body.metrics.json', metricsFor('body', passes)]])
const fleshFiles = (passes: boolean) => new Map([
  ['bones.glb', bytes('b')], ['muscles.glb', bytes('m')], ['fat.glb', bytes('f')], ['layers.glb', bytes('l')], ['flesh.metrics.json', metricsFor('flesh', passes)], ['look.png', bytes('p')],
])

test('the stages run design, views, sculpt, skeleton, muscle and fat, skin, paint, hair, rig, motion; the flesh reads the sculpt and skeleton, the skin the flesh too', () => {
  deepStrictEqual([...STAGES], ['design', 'views', 'sculpt', 'skeleton', 'flesh', 'skin', 'paint', 'hair', 'rig', 'motion'])
  deepStrictEqual(UPSTREAM.flesh, ['sculpt', 'skeleton'])
  deepStrictEqual(UPSTREAM.skin, ['sculpt', 'skeleton', 'flesh'])
  for (const stage of STAGES) for (const above of UPSTREAM[stage]) ok(STAGES.indexOf(above) < STAGES.indexOf(stage), `${stage} reads ${above}, which runs after it`)
})

test('the body boundary files have roles and labels of their own', () => {
  deepStrictEqual(fileInfo('body.npz'), { role: 'body-data', kind: 'data', layer: null, label: 'Body boundary fit' })
  deepStrictEqual(fileInfo('body.glb'), { role: 'body', kind: 'mesh', layer: 'skin', label: 'Body boundary (fitted to the sculpt)' })
  equal(fileInfo('body.metrics.json').role, 'metrics')
  equal(fileInfo('body.sculpt.glb').role, 'body-sculpt', 'the graft\'s own file keeps its role')
})

test('muscle and fat fits the body boundary first, then grows the flesh from that boundary in the same run, and keeps both ops\' files, numbers and checks', async () => {
  const { context, steps, written } = fakeContext('flesh', { sculpt: [entry('mold.glb'), entry('graft.json')], skeleton: SKELETON }, { fairness: 0.8, symmetry: 0.3, bodyFat: 0.2, muscle: 0.7 })
  await withWorker({ grow_body: bodyFiles(true), grow_flesh: fleshFiles(true) }, async (calls) => {
    const result = await flesh(context)
    deepStrictEqual(calls.map((call) => call.op), ['grow_body', 'grow_flesh'])
    deepStrictEqual(calls[0]!.inputs, ['mold.glb', 'fit.json', 'landmarks.json', 'graft.json'])
    deepStrictEqual(calls[1]!.inputs, ['body.npz', 'fit.json', 'skeleton.json'])
    deepStrictEqual(calls[0]!.params, { fairness: 0.8, symmetry: 0.3 }, 'the boundary settings go to the body op')
    deepStrictEqual(calls[1]!.params, { bodyFat: 0.2, muscle: 0.7 }, 'the flesh settings go to the flesh op')
    deepStrictEqual([...written.keys()].sort(), ['body.glb', 'body.metrics.json', 'body.npz', 'bones.glb', 'fat.glb', 'flesh.metrics.json', 'layers.glb', 'look.png', 'muscles.glb'])
    deepStrictEqual(result.metrics.map((metric) => metric.id), ['body-m', 'flesh-m'])
    deepStrictEqual(result.gates.map((gate) => [gate.id, gate.ok]), [['body-g', true], ['flesh-g', true]])
    // each op is a step of its own with its own gathering and its own worker step, in order
    deepStrictEqual(steps.filter((step) => step.lane === 'anatomy').map((step) => step.label), ["Fitting the body's boundary to the sculpt", 'Growing bones, muscle and fat inside the body boundary'])
    equal(steps.filter((step) => step.label === 'Gathering the inputs').length, 2)
  })
})

test('without a graft the body fit is sent no graft.json, and says so', async () => {
  const { context, steps } = fakeContext('flesh', { sculpt: [entry('mold.glb')], skeleton: SKELETON })
  await withWorker({ grow_body: bodyFiles(true), grow_flesh: fleshFiles(true) }, async (calls) => {
    await flesh(context)
    deepStrictEqual(calls[0]!.inputs, ['mold.glb', 'fit.json', 'landmarks.json'])
    ok(steps[0]!.logs.some((line) => line.startsWith('No graft.json')), 'the gathering step names what was left out')
  })
})

test('a missed check of the body fit does not stop the stage: the flesh is grown after it, and both ops\' numbers and checks are kept', async () => {
  const { context, written } = fakeContext('flesh', { sculpt: [entry('mold.glb')], skeleton: SKELETON })
  await withWorker({ grow_body: bodyFiles(false), grow_flesh: fleshFiles(true) }, async (calls) => {
    const result = await flesh(context)
    deepStrictEqual(calls.map((call) => call.op), ['grow_body', 'grow_flesh'], 'the flesh op ran after the missed check')
    deepStrictEqual(result.gates.map((gate) => [gate.id, gate.ok]), [['body-g', false], ['flesh-g', true]])
    deepStrictEqual(result.metrics.map((metric) => metric.id), ['body-m', 'flesh-m'])
    ok(written.has('body.glb') && written.has('body.npz') && written.has('fat.glb'))
  })
})

test('a body fit that finished without its body.npz stops the stage in words', async () => {
  const { context } = fakeContext('flesh', { sculpt: [entry('mold.glb')], skeleton: SKELETON })
  const files = bodyFiles(true)
  files.delete('body.npz')
  await withWorker({ grow_body: files, grow_flesh: fleshFiles(true) }, async () => {
    await rejects(flesh(context), /without its body\.npz/)
  })
})

test('the skin is the last layer: it is sent the flesh run\'s boundary and tissues, the mold, the skeleton\'s files and the sculpt\'s graft', async () => {
  const { context } = fakeContext('skin', { sculpt: [entry('mold.glb'), entry('graft.json')], skeleton: SKELETON, flesh: FLESH_RUN }, { detail: false })
  const answer = new Map([['skin.glb', bytes('s')], ['skin.npz', bytes('n')], ['skin.metrics.json', metricsFor('skin', true)]])
  await withWorker({ grow_skin: answer }, async (calls) => {
    const result = await skin(context)
    deepStrictEqual(calls.map((call) => call.op), ['grow_skin'])
    deepStrictEqual(calls[0]!.inputs, ['body.npz', 'fat.glb', 'muscles.glb', 'bones.glb', 'mold.glb', 'fit.json', 'landmarks.json', 'graft.json'])
    deepStrictEqual(calls[0]!.params, { detail: false })
    deepStrictEqual(result.gates.map((gate) => gate.ok), [true])
  })
})

test('the skin cannot run on a flesh run that lacks the tissues, and says which file is missing', async () => {
  const { context } = fakeContext('skin', { sculpt: [entry('mold.glb')], skeleton: SKELETON, flesh: [entry('body.npz')] })
  await withWorker({ grow_skin: new Map() }, async (calls) => {
    await rejects(skin(context), /no fat file/)
    equal(calls.length, 0, 'nothing was sent')
  })
})

/** A views run's files: the body ring's front view in both colours, and (with `ring`) the head ring's with its bust. */
function viewsRun(ring: boolean): RunFile[] {
  const file = (path: string, kind: RunFile['kind'], role: string, view: string | null = null): RunFile => ({ path, kind, role, label: path, bytes: 1, layer: null, view })
  const body = [file('cameras.json', 'data', 'cameras'), file('views/front.png', 'image', 'view', 'front'), file('true/front.png', 'image', 'reference', 'front')]
  return ring ? [...body, file('bust/cameras.json', 'data', 'bust-cameras'), file('bust/views/front.png', 'image', 'bust-view', 'front'),
    file('bust/true/front.png', 'image', 'bust-reference', 'front'), file('bust.glb', 'mesh', 'bust'), file('bust.json', 'data', 'bust-facts')] : body
}

/** The face pictures of a skin context whose sculpt was made from `files`; every picture's bytes are its own path. */
function facesOf(files: RunFile[]) {
  const { context, steps } = fakeContext('skin', {})
  context.madeFrom = (_above, ...path) => path.length === 1
    ? { run: { ...context.run, id: 'views-run', stage: 'views', files }, read: (at) => Promise.resolve(at.endsWith('cameras.json') ? bytes(JSON.stringify([{ id: 'front', file: 'view00_azim000.png' }])) : bytes(at)) }
    : null
  return facePictures(context).then((pictures) => ({ pictures: pictures.map((picture) => [picture.name, new TextDecoder().decode(picture.bytes)]), steps }))
}

test('the face pictures of a sculpt with a head ring: the body\'s front view and the head ring\'s under head_, each in the character\'s own colours', async () => {
  const { pictures, steps } = await facesOf(viewsRun(true))
  deepStrictEqual(pictures, [['view00_azim000.png', 'true/front.png'], ['head_view00_azim000.png', 'bust/true/front.png']])
  equal(steps[0]!.note, 'view00_azim000.png, head_view00_azim000.png')
  ok(steps[0]!.logs.includes('The design has no portrait.'))
})

test('the face pictures without a head ring are the body\'s front view alone', async () => {
  const { pictures } = await facesOf(viewsRun(false))
  deepStrictEqual(pictures, [['view00_azim000.png', 'true/front.png']])
})

test('paint runs StableDelight on the views when aiDelight is enabled and skips it when disabled', async () => {
  const viewFiles: RunFile[] = [
    { path: 'cameras.json', kind: 'data', role: 'cameras', label: 'cameras', bytes: 1, layer: null, view: null },
    { path: 'true/front.png', kind: 'image', role: 'reference', label: 'front', bytes: 1, layer: null, view: 'front' },
  ]
  const paintAnswer = new Map([['albedo.png', bytes('a')], ['paint.metrics.json', metricsFor('paint', true)]])
  const realPaint = { ...paintBackend }
  const seenInputs: Map<string, string>[] = []
  const engines: { engine: string; inputs: string[]; args: unknown }[] = []
  const weights: string[][] = []
  paintBackend.weights = (_ctx, stages) => { weights.push([...stages]); return Promise.resolve() }
  paintBackend.engine = (_ctx, call) => {
    engines.push({ engine: call.engine, inputs: call.inputs.map((item) => item.name), args: call.args })
    return Promise.resolve(new Map(call.inputs.map((item) => [item.name, bytes(`delit:${item.name}`)])) as never)
  }
  const realAnatomy = { ...anatomyBackend }
  anatomyBackend.ensure = () => Promise.resolve()
  anatomyBackend.run = (input) => {
    seenInputs.push(new Map(input.inputs.map((item) => [item.name, new TextDecoder().decode(item.bytes)])))
    return Promise.resolve({ result: {}, files: paintAnswer })
  }
  try {
    for (const aiDelight of [true, false]) {
      const { context } = fakeContext('paint', {
        views: viewFiles,
        sculpt: [entry('mold.glb'), entry('mold.json')],
        skin: [entry('skin.npz')],
      }, { aiDelight })
      const origUpstream = context.upstream
      context.upstream = (above) => {
        const up = origUpstream(above)
        if (above !== 'views') return up
        return { ...up, read: (at) => Promise.resolve(at === 'cameras.json' ? bytes(JSON.stringify([{ id: 'front', file: 'view00_azim000.png' }])) : bytes(`raw:${at}`)) }
      }
      await paint(context)
    }
    deepStrictEqual(weights, [['people-delight']], 'weights fetched once when aiDelight is true')
    equal(engines.length, 1, 'delight engine runs only when aiDelight is true')
    equal(engines[0]!.engine, 'delight')
    deepStrictEqual(engines[0]!.inputs, ['view00_azim000.png'])
    equal(seenInputs[0]!.get('view00_azim000.png'), 'delit:view00_azim000.png', 'delit bytes passed to grow_paint')
    equal(seenInputs[1]!.get('view00_azim000.png'), 'raw:true/front.png', 'raw bytes passed when aiDelight is false')
  } finally {
    Object.assign(paintBackend, realPaint)
    Object.assign(anatomyBackend, realAnatomy)
  }
})

test('paint extracts Marigold portrait normals from raw portrait.png when aiDelight is enabled and passes portrait.normal.png to grow_paint', async () => {
  const viewFiles: RunFile[] = [
    { path: 'cameras.json', kind: 'data', role: 'cameras', label: 'cameras', bytes: 1, layer: null, view: null },
    { path: 'true/front.png', kind: 'image', role: 'reference', label: 'front', bytes: 1, layer: null, view: 'front' },
  ]
  const paintAnswer = new Map([['albedo.png', bytes('a')], ['face.normal.png', bytes('n')], ['paint.metrics.json', metricsFor('paint', true)]])
  const realPaint = { ...paintBackend }
  const seenInputs: Map<string, string>[] = []
  const engines: { engine: string; tool: string; inputs: string[] }[] = []
  const weights: string[][] = []
  paintBackend.weights = (_ctx, stages) => { weights.push([...stages]); return Promise.resolve() }
  paintBackend.engine = (_ctx, call) => {
    engines.push({ engine: call.engine, tool: call.tool, inputs: call.inputs.map((item) => item.name) })
    if (call.tool === 'normal') return Promise.resolve(bytes('marigold-normal') as never)
    return Promise.resolve(new Map(call.inputs.map((item) => [item.name, bytes(`delit:${item.name}`)])) as never)
  }
  const realAnatomy = { ...anatomyBackend }
  anatomyBackend.ensure = () => Promise.resolve()
  anatomyBackend.run = (input) => {
    seenInputs.push(new Map(input.inputs.map((item) => [item.name, new TextDecoder().decode(item.bytes)])))
    return Promise.resolve({ result: {}, files: paintAnswer })
  }
  try {
    const { context, written } = fakeContext('paint', {
      views: viewFiles,
      sculpt: [entry('mold.glb'), entry('mold.json')],
      skin: [entry('skin.npz')],
    }, { aiDelight: true })
    const origUpstream = context.upstream
    context.upstream = (above) => {
      const up = origUpstream(above)
      if (above !== 'views') return up
      return { ...up, read: (at) => Promise.resolve(at === 'cameras.json' ? bytes(JSON.stringify([{ id: 'front', file: 'view00_azim000.png' }])) : bytes(`raw:${at}`)) }
    }
    context.madeFrom = (above, ...path) => above === 'views' && path.length === 1 && path[0] === 'design'
      ? { run: { ...context.run, id: 'design-run', stage: 'design', files: [entry('portrait.png')] }, read: () => Promise.resolve(bytes('raw-portrait')) }
      : null
    await paint(context)
    deepStrictEqual(weights, [['people-delight'], ['people-normals']])
    deepStrictEqual(engines.map((e) => [e.engine, e.tool]), [['delight', 'delight'], ['delight', 'normal']])
    equal(seenInputs[0]!.get('portrait.png'), 'delit:portrait.png')
    equal(seenInputs[0]!.get('portrait.eyes.png'), 'raw-portrait')
    equal(seenInputs[0]!.get('portrait.normal.png'), 'marigold-normal')
    ok(written.has('face.normal.png'))
  } finally {
    Object.assign(paintBackend, realPaint)
    Object.assign(anatomyBackend, realAnatomy)
  }
})
