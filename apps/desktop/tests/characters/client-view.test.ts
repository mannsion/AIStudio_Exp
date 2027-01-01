import { test } from 'bun:test'
import { deepStrictEqual, equal, ok } from 'node:assert/strict'
import { type Character, type LiveState, type Run, type RunFile, type StageId, STAGES } from '../../src/plugins/characters/contracts/types.ts'
import {
  activeRun, activity, badges, cardPicture, defaultOpacity, comparePair, currentStep, defaultVisible, doneCount, elapsed, formatNumber, formatParam, groupMetrics, growOrder, isBusy,
  defaultShading, layerSources, runAllPlan, runProgress, runToShow, shadings, staleReason, viewPictures, viewPlacement, withLive,
} from '../../src/plugins/characters/domain/view.ts'

/** The studio's view model: Run all's start, staleness words, layers by stage, shadings, the grow, activity and the ring of views. */

const image = (path: string, role: string): RunFile => ({ path, kind: 'image', role, label: path, bytes: 10, layer: null, view: null })
const data = (path: string, role: string): RunFile => ({ path, kind: 'data', role, label: path, bytes: 10, layer: null, view: null })
const mesh = (path: string, layer: RunFile['layer'], role = layer ?? 'mesh'): RunFile => ({ path, kind: 'mesh', role, label: path, bytes: 10, layer, view: null })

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

test('Run all starts at the first stage that is empty, failed or out of date', () => {
  let made = character()
  equal(runAllPlan(made).from, 'design')
  made = withRun(made, run('design', 'd1'))
  made = withRun(made, run('views', 'v1', { from: { design: 'd1' } }))
  equal(runAllPlan(made).from, 'sculpt')
  // a new design makes the views out of date: Run all starts there
  made = withRun(made, run('design', 'd2'))
  equal(runAllPlan(made).from, 'views')
  equal(staleReason(made, made.stages.views.runs[0]!), 'Out of date: made from an older design')
})

test('Run all needs a description or a sculpt, and with only a sculpt starts after it', () => {
  const empty = character('  ')
  deepStrictEqual(runAllPlan(empty), { from: null, reason: 'Describe the character first, or bring in a sculpt' })
  const sculpted = withRun(empty, run('sculpt', 's1'))
  equal(runAllPlan(sculpted).from, 'skeleton')
})

test('Run all says when everything is done', () => {
  let made = character()
  for (const stage of STAGES) made = withRun(made, run(stage, `${stage}1`, stage === 'skin' ? { from: { flesh: 'flesh1' } } : {}))
  deepStrictEqual(runAllPlan(made), { from: null, reason: 'Every stage is done' })
  equal(doneCount(badges(made)), 10)
  equal(isBusy(badges(made)), false)
})

test('the live run replaces its stored copy, and a run working counts as busy', () => {
  const stored = withRun(character(), run('skin', 'k1', { status: 'queued', startedAt: null, endedAt: null }), false)
  const live: LiveState = { characterId: 'yuki', run: run('skin', 'k1', { status: 'running', endedAt: null }), queued: [], preview: null }
  const merged = withLive(stored, live)
  equal(merged.stages.skin.runs.length, 1)
  equal(merged.stages.skin.runs[0]!.status, 'running')
  equal(badges(merged).skin, 'running')
  ok(isBusy(badges(merged)))
  // another character's live state changes nothing
  equal(withLive(stored, { ...live, characterId: 'other' }), stored)
})

test('a stage shows its own layers over the picked layers of the stages before it', () => {
  let made = character()
  made = withRun(made, run('sculpt', 's1', { files: [mesh('mold.glb', 'mold')] }))
  made = withRun(made, run('skeleton', 'b1', { files: [mesh('skeleton.glb', 'skeleton')] }))
  const skin = run('skin', 'k1', { files: [mesh('skin.glb', 'skin'), mesh('deviation.glb', null, 'deviation'), mesh('trust.glb', null, 'trust')] })
  made = withRun(made, skin)
  const sources = layerSources(made, 'skin', skin)
  deepStrictEqual(sources.map((source) => [source.layer, source.stage, source.own]), [['mold', 'sculpt', false], ['skeleton', 'skeleton', false], ['skin', 'skin', true]])
  deepStrictEqual([...defaultVisible(sources)], ['skin'])
  deepStrictEqual(shadings(skin, sources), ['clay', 'deviation', 'trust'], 'a bare skin has no colours to show')
  const painted = run('paint', 'p1', { files: [mesh('painted.glb', 'paint', 'painted')] })
  deepStrictEqual(shadings(painted, [...sources, { ...sources[2]!, layer: 'paint' as const }]), ['clay', 'color'], 'colour once a layer carries colours')
  deepStrictEqual([defaultShading('skin'), defaultShading('paint'), defaultShading('rig')], ['clay', 'color', 'color'])
  deepStrictEqual(comparePair(sources), { left: 'mold', right: 'skin' })
  // a stage with no layers of its own shows the latest earlier one
  const empty = layerSources(made, 'flesh', null)
  deepStrictEqual([...defaultVisible(empty)], ['skeleton'])
  deepStrictEqual(shadings(null, []), [])
})

test('each layer takes its best file: the mold over the sculpt, the skin over its detail and heat maps; the raw sculpt is never a layer', () => {
  let made = character()
  const sculpt = run('sculpt', 's1', { files: [mesh('raw.glb', null, 'raw'), mesh('sculpt.glb', 'mold', 'sculpt'), mesh('mold.glb', 'mold')] })
  made = withRun(made, sculpt)
  deepStrictEqual(layerSources(made, 'sculpt', sculpt).map((source) => [source.layer, source.path]), [['mold', 'mold.glb']])
  const skin = run('skin', 'k1', { files: [mesh('skin.deviation.glb', 'skin', 'deviation'), mesh('skin.hi.glb', 'skin', 'skin-detail'), mesh('skin.glb', 'skin'), mesh('hair.glb', 'hair')] })
  made = withRun(made, skin)
  deepStrictEqual(layerSources(made, 'skin', skin).filter((source) => source.own).map((source) => [source.layer, source.path]), [['skin', 'skin.glb'], ['hair', 'hair.glb']])
  // a skin run with a fine skin shows that: it is the surface the rig draws
  const fine = run('skin', 'k2', { files: [mesh('skin.glb', 'skin'), mesh('skin.fine.glb', 'skin', 'skin-fine-mesh'), mesh('skin.hi.glb', 'skin', 'skin-detail')] })
  deepStrictEqual(layerSources(withRun(made, fine), 'skin', fine).filter((source) => source.own).map((source) => [source.layer, source.path]), [['skin', 'skin.fine.glb']])
})

test('painted hair is its own layer and the painted skin its skin part; the rigged character keeps its hair inside', () => {
  let made = character()
  made = withRun(made, run('skin', 'k1', { files: [mesh('skin.glb', 'skin'), mesh('hair.glb', 'hair')] }))
  const paint = run('paint', 'p1', { files: [mesh('painted.glb', 'paint', 'painted'), mesh('hair.painted.glb', 'hair', 'hair-painted')] })
  made = withRun(made, paint)
  deepStrictEqual(layerSources(made, 'paint', paint).map((source) => [source.layer, source.path, source.own]),
    [['skin', 'skin.glb', false], ['hair', 'hair.painted.glb', true], ['paint', 'painted.glb#node=skin', true]])
  const rig = run('rig', 'r1', { files: [mesh('character.glb', 'character')] })
  made = withRun(made, rig)
  ok(!layerSources(made, 'rig', rig).some((source) => source.layer === 'hair'))
  // a painted skin without separate hair is the whole file
  const plain = run('paint', 'p2', { files: [mesh('painted.glb', 'paint', 'painted')] })
  deepStrictEqual(layerSources(withRun(character(), plain), 'paint', plain).map((source) => source.path), ['painted.glb'])
})

test('tissues held only in layers.glb are its named parts, its skin part the body boundary\'s; data files are never layers', () => {
  let made = withRun(character(), run('skeleton', 'b1', { files: [mesh('skeleton.glb', 'skeleton')] }))
  const flesh = run('flesh', 'f1', { status: 'failed', files: [mesh('layers.glb', null, 'layers'), mesh('fat.glb', 'fat'), data('keypoints.json', 'keypoints'), data('eyes.json', 'eyes')] })
  made = withRun(made, flesh, false)
  // a failed run's files still show when it is the one shown
  deepStrictEqual(layerSources(made, 'flesh', flesh).map((source) => [source.layer, source.path, source.own]),
    [['skeleton', 'skeleton.glb', false], ['bones', 'layers.glb#node=bones', true], ['muscles', 'layers.glb#node=muscles', true], ['fat', 'fat.glb', true], ['skin', 'layers.glb#node=skin', true]])
  equal(defaultOpacity('flesh', 'skin'), 0.2)
  equal(defaultOpacity('flesh', 'fat'), 0.3)
  equal(defaultOpacity('flesh', 'muscles'), 1)
  equal(defaultOpacity('skin', 'skin'), 0.5, 'the skin starts half see-through over the fat')
  equal(defaultOpacity('skin', 'fat'), 1)
  equal(defaultOpacity('paint', 'skin'), 1)
})

test('the card shows the picked design, else the newest look sheet', () => {
  let made = character()
  equal(cardPicture(made), null)
  made = withRun(made, run('sculpt', 's1', { createdAt: 10, files: [image('look.png', 'look')] }))
  made = withRun(made, run('skin', 'k1', { createdAt: 20, files: [image('look.png', 'look')] }))
  deepStrictEqual(cardPicture(made), { stage: 'skin', runId: 'k1', path: 'look.png' })
  made = withRun(made, run('design', 'd1', { createdAt: 5, files: [image('concept.png', 'concept'), image('look.png', 'look')] }))
  deepStrictEqual(cardPicture(made), { stage: 'design', runId: 'd1', path: 'concept.png' })
})

test('the grow plays bones, muscle, fat, skin, then hair, of those present', () => {
  let made = character()
  const flesh = run('flesh', 'f1', { files: [mesh('fat.glb', 'fat'), mesh('bones.glb', 'bones'), mesh('muscles.glb', 'muscles')] })
  const skin = run('skin', 'k1', { from: { flesh: 'f1' }, files: [mesh('skin.glb', 'skin'), mesh('hair.glb', 'hair')] })
  made = withRun(made, flesh)
  made = withRun(made, skin)
  deepStrictEqual(growOrder(layerSources(made, 'skin', skin)), ['bones', 'muscles', 'fat', 'skin', 'hair'])
  equal(comparePair(layerSources(made, 'skin', skin)), null, 'no mold, nothing to compare')
})

test('the flesh page shows the fitted body boundary as the skin layer; the skin page shows the skin over the fat', () => {
  let made = withRun(character(), run('sculpt', 's1', { files: [mesh('mold.glb', 'mold')] }))
  const flesh = run('flesh', 'f1', { files: [
    mesh('body.glb', 'skin', 'body'), data('body.npz', 'body-data'), mesh('fat.glb', 'fat'), mesh('bones.glb', 'bones'), mesh('muscles.glb', 'muscles'), mesh('layers.glb', null, 'layers'),
  ] })
  made = withRun(made, flesh)
  const fleshSources = layerSources(made, 'flesh', flesh)
  deepStrictEqual(fleshSources.map((source) => [source.layer, source.path, source.label]),
    [['mold', 'mold.glb', 'Mold'], ['bones', 'bones.glb', 'Bones'], ['muscles', 'muscles.glb', 'Muscle'], ['fat', 'fat.glb', 'Fat'], ['skin', 'body.glb', 'Body boundary']])
  deepStrictEqual(comparePair(fleshSources), { left: 'mold', right: 'skin' }, 'the sculpt against the boundary')
  // the skin page: the flesh stays, the skin run\'s own skin takes the boundary's place and shows first, with the fat beneath
  const skin = run('skin', 'k1', { from: { flesh: 'f1' }, files: [mesh('skin.glb', 'skin')] })
  made = withRun(made, skin)
  const skinSources = layerSources(made, 'skin', skin)
  deepStrictEqual(skinSources.map((source) => [source.layer, source.path, source.label, source.own]),
    [['mold', 'mold.glb', 'Mold', false], ['bones', 'bones.glb', 'Bones', false], ['muscles', 'muscles.glb', 'Muscle', false], ['fat', 'fat.glb', 'Fat', false], ['skin', 'skin.glb', 'Skin', true]])
  deepStrictEqual([...defaultVisible(skinSources, 'skin')].sort(), ['fat', 'skin'])
  deepStrictEqual([...defaultVisible(skinSources)], ['skin'], 'other stages open on their own layers only')
  // before the skin is made, the skin page shows the flesh stage's boundary where the skin will be
  const before = withRun(character(), flesh)
  deepStrictEqual(layerSources(before, 'skin', null).filter((source) => source.layer === 'skin').map((source) => [source.path, source.label]), [['body.glb', 'Body boundary']])
})

test('a character made in the old order shows its skin and its muscle and fat as out of date, and nothing breaks', () => {
  let made = character()
  for (const [stage, from] of [['design', {}], ['views', { design: 'design1' }], ['sculpt', { views: 'views1' }], ['skeleton', { sculpt: 'sculpt1' }]] as const) made = withRun(made, run(stage, `${stage}1`, { from }))
  // the old order: the skin made from the sculpt and the skeleton, the flesh made from that skin
  made = withRun(made, run('skin', 'skin1', { from: { sculpt: 'sculpt1', skeleton: 'skeleton1' }, files: [mesh('skin.glb', 'skin')] }))
  made = withRun(made, run('flesh', 'flesh1', { from: { skeleton: 'skeleton1', skin: 'skin1' }, files: [mesh('fat.glb', 'fat'), mesh('layers.glb', null, 'layers')] }))
  made = withRun(made, run('paint', 'paint1', { from: { views: 'views1', sculpt: 'sculpt1', skin: 'skin1' } }))
  const states = badges(made)
  equal(states.skin, 'stale')
  equal(states.flesh, 'stale')
  equal(states.paint, 'done', 'paint is made from the picked skin and stays until a new skin is picked')
  equal(staleReason(made, made.stages.skin.runs[0]!), 'Out of date: made before the muscle and fat, in the old order')
  equal(staleReason(made, made.stages.flesh.runs[0]!), 'Out of date: made from a skin, in the old order')
  equal(runAllPlan(made).from, 'flesh', 'Run all starts at the muscle and fat, then the skin follows')
  // the pages still draw what the old runs have
  ok(layerSources(made, 'flesh', made.stages.flesh.runs[0]!).length > 0)
  ok(layerSources(made, 'paint', null).length > 0)
  // new runs in the new order are current
  made = withRun(made, run('flesh', 'flesh2', { from: { sculpt: 'sculpt1', skeleton: 'skeleton1' } }))
  equal(badges(made).flesh, 'done')
  equal(badges(made).skin, 'stale', 'the skin was made before this flesh')
  made = withRun(made, run('skin', 'skin2', { from: { sculpt: 'sculpt1', skeleton: 'skeleton1', flesh: 'flesh2' } }))
  equal(badges(made).skin, 'done')
  equal(badges(made).paint, 'stale', 'paint was made from the old skin')
})

test('a new pick of the flesh run makes the skin out of date', () => {
  let made = character('  ')
  for (const [stage, from] of [['sculpt', {}], ['skeleton', { sculpt: 'sculpt1' }], ['flesh', { sculpt: 'sculpt1', skeleton: 'skeleton1' }], ['skin', { sculpt: 'sculpt1', skeleton: 'skeleton1', flesh: 'flesh1' }]] as const) {
    made = withRun(made, run(stage, `${stage}1`, { from }))
  }
  equal(badges(made).skin, 'done')
  made = withRun(made, run('flesh', 'flesh2', { from: { sculpt: 'sculpt1', skeleton: 'skeleton1' } }))
  equal(badges(made).skin, 'stale')
  equal(staleReason(made, made.stages.skin.runs[0]!), 'Out of date: made from an older muscle and fat')
  equal(runAllPlan(made).from, 'skin')
})

test('the run shown is the chosen one while it exists, else the working, picked or newest run', () => {
  let made = character()
  made = withRun(made, run('design', 'd1'))
  made = withRun(made, run('design', 'd2', { createdAt: 2000 }), false)
  equal(runToShow(made, 'design', '')?.id, 'd1')
  equal(runToShow(made, 'design', 'd2')?.id, 'd2')
  equal(runToShow(made, 'design', 'gone')?.id, 'd1')
  // a new run working leaves the picked one in view; it is the active run
  made = withRun(made, run('design', 'd3', { status: 'running', createdAt: 3000, endedAt: null }), false)
  equal(runToShow(made, 'design', '')?.id, 'd1')
  equal(activeRun(made, 'design')?.id, 'd3')
  equal(activeRun(made, 'views'), null)
  // with nothing picked the working run is shown
  const fresh = withRun(character(), run('sculpt', 's1', { status: 'running', endedAt: null }), false)
  equal(runToShow(fresh, 'sculpt', '')?.id, 's1')
  deepStrictEqual(activity(made.stages.design.runs).map((group) => group.run.id), ['d3', 'd2', 'd1'])
})

test('progress, the current step and elapsed time', () => {
  const step = (id: string, status: Run['status'], progress: number | null, startedAt: number | null) =>
    ({ id, label: id, lane: 'anatomy' as const, status, startedAt, endedAt: status === 'done' ? 2000 : null, progress, note: '', jobId: null, log: [], error: null })
  const working = run('skin', 'k1', { status: 'running', endedAt: null, steps: [step('a', 'done', 1, 1000), step('b', 'running', 0.5, 1500), step('c', 'queued', null, null)] })
  equal(runProgress(working), 0.5)
  equal(currentStep(working)?.id, 'b')
  equal(runProgress(run('skin', 'k2')), null)
  equal(elapsed(working, 4000), 3000)
  equal(elapsed({ startedAt: null, endedAt: null }, 4000), null)
})

test('numbers and settings read plainly', () => {
  equal(formatNumber(0.123456), '0.123')
  equal(formatNumber(12.3456), '12.35')
  equal(formatNumber(1234.56), '1234.6')
  equal(formatParam(true), 'on')
  equal(formatParam(''), '(empty)')
  equal(formatParam(null), 'none')
  deepStrictEqual(groupMetrics([
    { id: 'a', label: 'A', value: 1, unit: '', group: 'Skin' }, { id: 'b', label: 'B', value: 2, unit: '', group: '' }, { id: 'c', label: 'C', value: 3, unit: '', group: 'Skin' },
  ]).map((group) => [group.group, group.metrics.map((metric) => metric.id)]), [['Skin', ['a', 'c']], ['Other', ['b']]])
})

test('views sit on the ring by their camera; a raised camera over an eye-level one goes inside; unknown ids are off the ring', () => {
  const placed = viewPlacement(['front', 'left', 'frontLeft', 'frontLeftHigh', 'frontRight', 'mystery'])
  deepStrictEqual(placed.map((item) => [item.id, item.camera?.id ?? null, item.azimuth, item.elevation, item.inner]), [
    ['front', 'front', 0, 0, false], ['left', 'left', 90, 20, false], ['frontLeft', 'frontLeft', 45, 0, false],
    ['frontLeftHigh', 'frontLeftHigh', 45, 20, true], ['frontRight', 'frontRight', 315, 0, false], ['mystery', null, 0, 0, false],
  ])
  // alone, a high diagonal has nothing under it to clear
  equal(viewPlacement(['frontRightHigh'])[0]!.inner, false)
})

test('the views page shows each camera in its own colours, as the sculptor reads it, or its guide', () => {
  const picture = (path: string, role: string, view: string | null): RunFile => ({ path, kind: 'image', role, label: path, bytes: 1, layer: null, view })
  const files = [
    picture('views/a.png', 'view', 'front'), picture('views/b.png', 'view', 'left'),
    picture('references/a.png', 'reference', 'front'), picture('guides/front.png', 'guide', 'front'), picture('guides/left.png', 'guide', 'left'), picture('sheet.png', 'sheet', null),
  ]
  const paths = (show: 'views' | 'sculptor' | 'guides') => viewPictures(files, show).shown.map((item) => [item.view.view, item.file.path])
  deepStrictEqual(paths('views'), [['front', 'references/a.png'], ['left', 'views/b.png']], 'the true colours where the run kept them')
  deepStrictEqual(paths('sculptor'), [['front', 'views/a.png'], ['left', 'views/b.png']], 'the copies the sculptor reads')
  deepStrictEqual(paths('guides'), [['front', 'guides/front.png'], ['left', 'guides/left.png']], 'the guides')
  deepStrictEqual(viewPictures(files, 'views').has, { views: true, sculptor: true, guides: true })
  deepStrictEqual(viewPictures(files.filter((file) => file.role === 'view'), 'views').has, { views: true, sculptor: false, guides: false }, 'an older run: only its views')
  deepStrictEqual(viewPictures([], 'guides'), { shown: [], has: { views: false, sculptor: false, guides: false } })
})
