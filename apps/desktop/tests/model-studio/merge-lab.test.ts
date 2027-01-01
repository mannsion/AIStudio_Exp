import { test } from 'bun:test'
import type {
  MergeCompareResult, MergeContributionResult, MergeDecomposeResult, MergeOptimization, MergeRecipe, MergeSource,
} from '../../src/plugins/model-studio/contracts/merge.ts'
import { createMergeValidation } from '../../src/plugins/model-studio/contracts/merge-validation.ts'
import {
  aggregateCompare, aggregateContribution, aggregateDecompose, decomposeToRecipe, keyCell, overlayValues, similarityMatrix, suggestions,
} from '../../src/plugins/model-studio/domain/merge/analysis.ts'
import { architectureView, discoverBlocks } from '../../src/plugins/model-studio/domain/merge/architectures.ts'
import { applyAxis, axisChoices, axisValueLabel, planPlot } from '../../src/plugins/model-studio/domain/merge/axes.ts'
import { diffRecipes } from '../../src/plugins/model-studio/domain/merge/diff.ts'
import { parseRecipeImport, recipeExport } from '../../src/plugins/model-studio/domain/merge/exchange.ts'
import { addOperation, connect, type MergeGraph } from '../../src/plugins/model-studio/domain/merge/graph.ts'
import { bandAverages, cellValue, emptyWeights, setBand } from '../../src/plugins/model-studio/domain/merge/matrix.ts'
import { applyDimensions, bestTrial, mulberry32, proposeTrials, rounds, startValues, type MergeTrial } from '../../src/plugins/model-studio/domain/merge/optimizer.ts'
import { defaultRecipe } from '../../src/plugins/model-studio/domain/merge/recipe.ts'
import { bandsString, importMBW, matchCounts, parseBandsString, parseRulesText, rulesToText } from '../../src/plugins/model-studio/domain/merge/rules-text.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const near = (a: number, b: number, tolerance = 1e-6) => Math.abs(a - b) <= tolerance

const names = ['first.weight', 'last.linear.weight']
for (let n = 0; n < 28; n++) names.push(`blocks.${n}.attn.wq.weight`, `blocks.${n}.attn.wv.weight`, `blocks.${n}.mlp.up.weight`)
const blocks = discoverBlocks('krea2', 'model', names)
const view = architectureView('krea2', 'model', blocks)

const source = (id: string): MergeSource => ({
  id, record: `rec-${id}`, sha256: id === 'A' ? 'aa' : null, name: `Model ${id}`, version: null, family: 'krea2', kind: 'diffusion-model', feeds: 'model',
  folder: 'diffusion_models', file: `krea2/${id}.safetensors`, precision: 'bf16', quantized: null, size: 1, triggerWords: [], mergedFrom: null,
})
const sources = ['A', 'B', 'C'].map(source)
const base = (): MergeRecipe => defaultRecipe('model', 'krea2', sources.slice(0, 2), view)

const stat = (key: string, numel: number, rel: number, cos: number) => ({ key, numel, shape: [numel], norms: { A: 1, B: 1 }, rel: { B: rel }, cos: { B: cos } })
const compare = (): MergeCompareResult => ({
  kind: 'compare', anchor: 'A', base: null, members: ['A', 'B'], sample: 1, seconds: 1,
  keys: [
    stat('blocks.0.attn.wq.weight', 100, 0.1, 0.9), stat('blocks.0.mlp.up.weight', 300, 0.3, 0.7),
    stat('blocks.25.attn.wq.weight', 100, 0.5, 0.5), stat('first.weight', 10, 0.2, 0.8),
  ],
  pairs: { 'A|B': { cos: 0.9, rel: 0.2 } },
})

test('keys land on their block, band and element, with or without the file prefix', () => {
  const cell = keyCell(view, 'model.diffusion_model.blocks.3.mlp.up.weight')
  assert(cell && cell.block === 'block.3' && cell.band === 'early' && cell.element === 'mlp', JSON.stringify(cell))
  assert(keyCell(view, 'blocks.0.attn.wq.weight')?.element === 'attn_qk')
  assert(keyCell(view, 'blocks.0.attn.wv.weight')?.element === 'attn_v')
  assert(keyCell(view, 'nothing.here.weight') === null)
})

test('compare aggregates are numel-weighted per cell, block and band', () => {
  const agg = aggregateCompare(compare(), view)
  assert(agg.cells['block.0'].attn_qk.rel.B === 0.1 && agg.cells['block.0'].mlp.rel.B === 0.3)
  assert(near(agg.blocks['block.0'].rel.B, 0.25), `block mean ${agg.blocks['block.0'].rel.B}`)
  assert(agg.blocks['block.0'].numel === 400)
  assert(agg.bands.early.rel.B === 0.25 && agg.bands.late.rel.B === 0.5 && agg.bands.input.rel.B === 0.2)
  assert(agg.bands.early.conflict === undefined && agg.bands.early.tnorm === undefined)
  const values = overlayValues(compare(), view, 'rel', 'B')
  assert(values['block.0'].attn_qk === 0.1 && values['block.25'].attn_qk === 0.5)
  assert(Object.keys(overlayValues(compare(), view, 'activation', null)).length === 0, 'traces are not analyses')
})

test('conflict and task-vector size aggregate when a base is given', () => {
  const result = compare()
  result.base = 'C'
  result.keys[0] = { ...result.keys[0], tnorm: { B: 0.2 }, conflict: 0.4 }
  result.keys[1] = { ...result.keys[1], tnorm: { B: 0.6 }, conflict: 0.2 }
  const agg = aggregateCompare(result, view)
  assert(near(agg.blocks['block.0'].conflict ?? -1, (0.4 * 100 + 0.2 * 300) / 400), 'weighted conflict')
  assert(near(agg.bands.early.tnorm?.B ?? -1, (0.2 * 100 + 0.6 * 300) / 400))
  assert(overlayValues(result, view, 'conflict', null)['block.0'].attn_qk === 0.4)
})

test('suggestions point at where a member differs most, with the matching preset', () => {
  const found = suggestions(compare(), view, sources)
  const late = found.find((item) => item.id === 'compare-B-late')
  assert(late, JSON.stringify(found.map((item) => item.id)))
  assert(late.apply?.preset === 'style' && late.detail.includes('Late') && late.detail.includes('Style'), late.detail)
  const flat: MergeCompareResult = { ...compare(), keys: compare().keys.map((item) => ({ ...item, rel: { B: 0.2 } })) }
  assert(suggestions(flat, view, sources).every((item) => !item.id.startsWith('compare-')), 'a flat result suggests nothing')
})

test('the similarity matrix reads pairs in either order and is 1 on the diagonal', () => {
  const result: MergeCompareResult = { ...compare(), base: 'C', members: ['A', 'B'], pairs: { 'B|A': { cos: 0.9, rel: 0.2, tcos: 0.3 } } }
  const matrix = similarityMatrix(result)
  assert(matrix.members.join() === 'A,B' && matrix.cos[0][0] === 1 && matrix.cos[0][1] === 0.9 && matrix.cos[1][0] === 0.9)
  assert(matrix.tcos && matrix.tcos[0][1] === 0.3)
  assert(similarityMatrix(compare()).tcos === null)
})

test('decompose aggregates and rebuilds as a task-arithmetic graph with a map per parent', () => {
  const result: MergeDecomposeResult = {
    kind: 'decompose', target: 'M', parents: ['B', 'C'], base: 'A', sample: 1, seconds: 1,
    keys: [
      { key: 'blocks.0.attn.wq.weight', numel: 100, coef: { B: 0.3, C: 0.7 }, r2: 1, residual: 0 },
      { key: 'blocks.25.attn.wq.weight', numel: 100, coef: { B: 0.9, C: 0.1 }, r2: 0.8, residual: 0.4 },
    ],
    overall: { coef: { B: 0.5, C: 0.5 }, r2: 0.9 },
  }
  const agg = aggregateDecompose(result, view)
  assert(agg.blocks['block.0'].coef.B === 0.3 && agg.bands.late.r2 === 0.8 && agg.cells['block.25'].attn_qk.coef.C === 0.1)
  const graph: MergeGraph = decomposeToRecipe(result, view, sources)
  const node = graph.nodes[0]
  assert(graph.output === 'n1' && node.method === 'task_arithmetic' && node.base === 'A' && node.inputs.map((input) => input.ref).join() === 'B,C')
  const b = node.inputs[0].weights
  assert(b && b.matrix['block.0'].attn_qk === 0.3 && b.matrix['block.25'].attn_qk === 0.9, 'per-cell coefficients')
  assert(b.matrix['block.5'].mlp === 0.5 && b.default === 0.5, 'cells without data take the overall coefficient')
  const sums = suggestions(result, view, sources)
  assert(sums.some((item) => item.id === 'decompose-overall' && item.title.includes('90%')), JSON.stringify(sums.map((item) => item.title)))
})

test('contribution names the source each block is closest to', () => {
  const result: MergeContributionResult = {
    kind: 'contribution', candidate: 'c1', members: ['A', 'B'], sample: 1, seconds: 1,
    keys: [
      { key: 'blocks.0.attn.wq.weight', numel: 100, rel: { A: 0.05, B: 0.3 }, cos: { A: 0.99, B: 0.9 } },
      { key: 'blocks.25.attn.wq.weight', numel: 100, rel: { A: 0.4, B: 0.1 }, cos: { A: 0.8, B: 0.97 } },
    ],
  }
  const agg = aggregateContribution(result, view)
  assert(agg.blocks['block.0'].closest === 'A' && agg.bands.late.closest === 'B')
})

test('axes list what a recipe offers and apply a value to the right operation', () => {
  const recipe = base()
  const choices = axisChoices(recipe, view)
  assert(choices.some((item) => item.kind === 'strength') && choices.some((item) => item.kind === 'band' && item.target === 'late'))
  const preset = choices.find((item) => item.kind === 'preset')
  assert(preset && preset.options?.includes('style') && preset.range === null)
  assert(choices.some((item) => item.kind === 'input-weight' && item.target === 'B'))

  const late = applyAxis(recipe, { kind: 'band', node: null, target: 'late' }, 0.9, view)
  assert(late.model.mode === 'merge' && cellValue(late.model.weights, 'block.25', 'mlp') === 0.9 && cellValue(late.model.weights, 'block.0', 'mlp') === 0.5)
  const weight = applyAxis(recipe, { kind: 'input-weight', node: null, target: 'B' }, 0.6, view)
  assert(weight.model.mode === 'merge' && weight.model.inputs[1].weight === 0.6)
  const styled = applyAxis(recipe, { kind: 'preset', node: null, target: null }, 'style', view)
  assert(styled.model.mode === 'merge' && cellValue(styled.model.weights, 'block.0', 'mlp') === 0 && cellValue(styled.model.weights, 'block.25', 'mlp') === 0.5)
  const method = applyAxis(recipe, { kind: 'method', node: null, target: null }, 'slerp', view)
  assert(method.model.mode === 'merge' && method.model.method === 'slerp')
  assert(applyAxis(recipe, { kind: 'band', node: null, target: 'late' }, Number.NaN, view) === recipe, 'a bad value changes nothing')
  assert(axisValueLabel({ kind: 'strength' }, 1.5) === '×1.5' && axisValueLabel({ kind: 'preset' }, 'style') === 'Style' && axisValueLabel({ kind: 'band' }, 0.8) === '.8')
})

test('axes address graph operations by node', () => {
  let { graph } = addOperation({ mode: 'graph', nodes: [], output: '' }, 'weighted_sum', view)
  graph = connect(connect(graph, { from: 'A', to: 'n1', slot: 0 }), { from: 'B', to: 'n1', slot: 1 })
  const more = addOperation(graph, 'weighted_sum', view)
  graph = connect(connect(more.graph, { from: 'n1', to: 'n2', slot: 0 }), { from: 'C', to: 'n2', slot: 1 })
  const recipe: MergeRecipe = { ...base(), model: { ...graph, output: 'n2' } }
  const choices = axisChoices(recipe, view)
  assert(choices.some((item) => item.node === 'n1' && item.kind === 'default') && choices.some((item) => item.node === 'n2' && item.kind === 'default'))
  const first = applyAxis(recipe, { kind: 'default', node: 'n1', target: null }, 0.2, view)
  assert(first.model.mode === 'graph' && first.model.nodes[0].weights.default === 0.2 && first.model.nodes[1].weights.default === 0.5)
  const output = applyAxis(recipe, { kind: 'default', node: null, target: null }, 0.7, view)
  assert(output.model.mode === 'graph' && output.model.nodes[1].weights.default === 0.7, 'no node: the output operation')
})

test('an XY plan is row by row, x applied then y', () => {
  const cells = planPlot(
    base(),
    { kind: 'default', node: null, target: null, values: [0.2, 0.4, 0.6], label: 'α' },
    { kind: 'band', node: null, target: 'late', values: [0.5, 1], label: 'Late' },
    view,
  )
  assert(cells.length === 6)
  assert(cells.map((cell) => `${cell.x}${cell.y}`).join() === '00,10,20,01,11,21')
  assert(cells[2].recipe.model.mode === 'merge' && cells[2].recipe.model.weights.default === 0.6)
  const last = cells[3].recipe.model
  assert(last.mode === 'merge' && cellValue(last.weights, 'block.25', 'mlp') === 1 && cellValue(last.weights, 'block.0', 'mlp') === 0.2)
  assert(cells[0].label === 'α α .2 · Late .5', cells[0].label)
  assert(planPlot(base(), { kind: 'strength', node: null, target: null, values: [0.5, 1], label: 'S' }, null, view).length === 2)
})

const dims = [
  { kind: 'band' as const, node: null, target: 'early', min: 0, max: 1 },
  { kind: 'band' as const, node: null, target: 'late', min: 0, max: 1 },
]
const run = (patch: Partial<MergeOptimization> = {}): Pick<MergeOptimization, 'dimensions' | 'population' | 'budget' | 'seed' | 'trials'> =>
  ({ dimensions: dims, population: 4, budget: 12, seed: 7, trials: [], ...patch })
const trial = (round: number, values: number[], score: number | null): MergeTrial => ({ candidate: `c${round}-${values.join('-')}`, round, values, score, scores: {}, status: 'done', note: null })

test('the optimizer proposes the same recipes for the same seed, inside the ranges and never twice', () => {
  const start = startValues(base(), dims, view)
  assert(start.join() === '0.5,0.5', `start ${start}`)
  const a = proposeTrials(run(), 0, start)
  const b = proposeTrials(run(), 0, start)
  assert(JSON.stringify(a) === JSON.stringify(b), 'deterministic')
  assert(a.length === 4 && a[0].join() === '0.5,0.5', 'the start comes first')
  assert(a.every((point) => point.every((value) => value >= 0 && value <= 1)))
  for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) assert(a[i].some((value, at) => Math.abs(value - a[j][at]) > 0.01), 'no repeats')
  assert(JSON.stringify(proposeTrials(run({ seed: 8 }), 0, start)) !== JSON.stringify(a), 'another seed, other points')
  const first = mulberry32(1)
  const second = mulberry32(1)
  assert(first() === second() && first() !== first())
})

test('later rounds draw around the best trials with a shrinking step and stop at the budget', () => {
  const start = [0.5, 0.5]
  const tried = [trial(0, [0.5, 0.5], 4), trial(0, [0.2, 0.9], 8), trial(0, [0.8, 0.1], 2), trial(0, [0.3, 0.7], 6)]
  const next = proposeTrials(run({ trials: tried }), 1, start)
  assert(next.length === 4)
  for (const point of next) for (const old of tried) assert(point.some((value, at) => Math.abs(value - old.values[at]) > 0.01), 'never a tried point')
  const meanLate = next.reduce((sum, point) => sum + point[1], 0) / next.length
  assert(meanLate > 0.5, `the draw leans to the best (late ${meanLate})`)
  const spread = (points: number[][]) => Math.max(...points.map((point) => point[0])) - Math.min(...points.map((point) => point[0]))
  const later = proposeTrials(run({ trials: [...tried, ...next.map((point) => trial(1, point, 1))], budget: 100 }), 6, start)
  assert(later.length === 4 && spread(later) < spread(next) + 0.3, 'the step shrinks')
  assert(proposeTrials(run({ trials: tried, budget: 4 }), 1, start).length === 0, 'no budget left')
  assert(proposeTrials(run({ trials: tried, budget: 6 }), 1, start).length === 2, 'what the budget has left')
  assert(proposeTrials(run({ dimensions: [] }), 0, []).length === 0)
})

test('best trial, rounds and applying dimensions', () => {
  const trials = [trial(0, [0.1, 0.1], 5), { ...trial(0, [0.2, 0.2], 9), status: 'failed' as const }, trial(0, [0.3, 0.3], 7), trial(1, [0.4, 0.4], 7)]
  assert(bestTrial(trials)?.values[0] === 0.3, 'failed trials do not count and the earlier tie wins')
  assert(bestTrial([]) === null)
  assert(rounds({ budget: 10, population: 4 }) === 3 && rounds({ budget: 12, population: 4 }) === 3)
  const next = applyDimensions(base(), dims, [0.2, 0.9], view)
  assert(next.model.mode === 'merge')
  const averages = bandAverages(view, next.model.weights)
  assert(averages.find((item) => item.band === 'early')?.value === 0.2 && averages.find((item) => item.band === 'late')?.value === 0.9)
})

test('rules text round-trips, reports bad lines and counts matches', () => {
  const text = '# keep late blocks near A\n^blocks\\.2[0-7]\\. = 0.8\n\n(unclosed = 0.5\nnot a rule\n^first\\. = 5\n^blocks\\. = .25  # the rest'
  const parsed = parseRulesText(text)
  assert(parsed.rules.length === 2 && parsed.rules[0][0] === '^blocks\\.2[0-7]\\.' && parsed.rules[1][1] === 0.25, JSON.stringify(parsed.rules))
  assert(parsed.problems.map((item) => item.line).join() === '4,5,6', JSON.stringify(parsed.problems))
  assert(parseRulesText(rulesToText(parsed.rules)).rules.length === 2 && rulesToText([['^a', 0.5]]) === '^a = 0.5')
  assert(parseRulesText('(?=x)y = 1').rules.length === 1, 'the last = splits a line')

  const counts = matchCounts(
    [['^blocks\\.1\\.', 0.5], ['^blocks\\.', 0.2]],
    ['model.diffusion_model.blocks.1.attn.wq.weight', 'model.diffusion_model.blocks.2.attn.wq.weight', 'model.diffusion_model.first.weight'],
    ['model.diffusion_model.'],
  )
  assert(counts.counts.join() === '1,1' && counts.shadowed.join() === '0,1' && counts.unmatched === 1 && counts.total === 3, JSON.stringify(counts))
})

test('band strings print and parse', () => {
  const weights = setBand(view, emptyWeights(view, 0.5), 'late', 0.8)
  const text = bandsString(view, weights)
  assert(text === 'Input .5, Early .5, Middle .5, Late .8, Output .5', text)
  const parsed = parseBandsString(view, 'late .8, Input: 1; Bogus .3, middle')
  assert(parsed.bands.late === 0.8 && parsed.bands.input === 1 && parsed.problems.length === 2, JSON.stringify(parsed))
})

test('SuperMerger block weights land on the SDXL blocks, BASE on the rest', () => {
  const keys = ['time_embed.0.weight', 'label_emb.0.0.weight', 'out.0.weight']
  for (let n = 0; n < 9; n++) keys.push(`input_blocks.${n}.1.transformer_blocks.0.attn1.to_q.weight`, `output_blocks.${n}.1.transformer_blocks.0.attn1.to_q.weight`)
  keys.push('middle_block.1.transformer_blocks.0.attn1.to_q.weight')
  const sdxl = architectureView('sdxl', 'model', discoverBlocks('sdxl', 'model', keys))
  const values = [0.1, ...Array.from({ length: 9 }, (_, n) => 0.2 + n / 100), 0.5, ...Array.from({ length: 9 }, (_, n) => 0.6 + n / 100)]
  const imported = importMBW(sdxl, values.join(','))
  assert(imported.format === 'mbw-sdxl' && imported.problems.length === 0, JSON.stringify(imported.problems))
  const cell = (block: string) => Object.values(imported.weights.matrix[block])[0]
  assert(cell('in.0') === 0.2 && cell('in.8') === 0.28 && cell('mid') === 0.5 && cell('out.0') === 0.6 && cell('out.8') === 0.68)
  assert(cell('time_embed') === 0.1 && cell('out') === 0.1 && imported.weights.default === 0.1, 'BASE goes to everything outside the blocks')
  const wrong = importMBW(view, values.join(','))
  assert(wrong.format === null && wrong.problems.length === 1, 'Krea 2 has no input/output blocks')
  assert(importMBW(view, 'late .8').format === 'bands')
  const perBlock = importMBW(view, view.blocks.map((_, at) => at / 100).join(' '))
  assert(perBlock.format === 'blocks' && Object.values(perBlock.weights.matrix[view.blocks[3].id])[0] === 0.03)
  assert(importMBW(view, '1, 2, 3').format === null)
})

test('a diff lists methods, parameters, inputs, bands and outputs that differ', () => {
  const before = base()
  let after = applyAxis(before, { kind: 'band', node: null, target: 'late' }, 0.9, view)
  after = applyAxis(after, { kind: 'method', node: null, target: null }, 'slerp', view)
  after = { ...after, output: { ...after.output, dtype: 'fp16' } }
  const changes = diffRecipes(before, after, view, sources)
  const paths = changes.map((item) => item.path)
  assert(paths.includes('model.n1.method') && paths.includes('model.n1.band.late') && paths.includes('output.dtype'), paths.join())
  const late = changes.find((item) => item.path === 'model.n1.band.late')
  assert(late && late.from === '.5' && late.to === '.9' && late.label.includes('Late'))
  assert(diffRecipes(before, before, view, sources).length === 0)
  const removed = diffRecipes(before, { ...before, model: { mode: 'keep', source: 'A' } }, view, sources)
  assert(removed.length === 1 && removed[0].path === 'model.mode', JSON.stringify(removed))
  const rules = diffRecipes(before, { ...before, model: before.model.mode === 'merge' ? { ...before.model, weights: { ...before.model.weights, rules: [['^first\\.', 0.1]] } } : before.model }, view, sources)
  assert(rules.some((item) => item.path === 'model.n1.rules'))
})

test('a recipe exports with its models and imports back, checked', () => {
  const recipe = base()
  const text = recipeExport(recipe, sources)
  const parsed = JSON.parse(text)
  assert(parsed.format === 'aistudio.merge-recipe' && parsed.sources.length === 2 && parsed.sources[0].sha256 === 'aa')
  const back = parseRecipeImport(text)
  assert(!('problem' in back), JSON.stringify(back))
  assert(JSON.stringify(back.recipe) === JSON.stringify(recipe))
  assert(back.sources.map((item) => item.id).join() === 'A,B' && back.sources[0].record === 'rec-A' && back.sources[1].sha256 === null)

  const bare = parseRecipeImport(JSON.stringify(recipe))
  assert(!('problem' in bare) && bare.sources.map((item) => item.name).join() === 'A,B', 'a bare recipe lists its letters')
  assert('problem' in parseRecipeImport('{nope'), 'not JSON')
  assert('problem' in parseRecipeImport('[]'), 'not an object')
  assert('problem' in parseRecipeImport(JSON.stringify({ format: 'other', recipe })), 'another format')
  const broken = parseRecipeImport(JSON.stringify({ ...recipe, architecture: 'nope' }))
  assert('problem' in broken && broken.problem.includes('architecture'), JSON.stringify(broken))
})

test('the schemas accept graph recipes, custom rules and the new experiment fields', () => {
  const validation = createMergeValidation(null)
  let { graph } = addOperation({ mode: 'graph', nodes: [], output: '' }, 'weighted_sum', view)
  graph = connect(connect(graph, { from: 'A', to: 'n1', slot: 0 }), { from: 'B', to: 'n1', slot: 1 })
  graph = { ...graph, nodes: [{ ...graph.nodes[0], inputs: [graph.nodes[0].inputs[0], { ...graph.nodes[0].inputs[1], weights: emptyWeights(view, 1) }], weights: { ...emptyWeights(view, 0.5), rules: [['^blocks\\.0\\.', 0.1]] } }] }
  const recipe: MergeRecipe = { ...base(), model: graph }
  assert(validation.parseMergeRecipe(recipe).model.mode === 'graph')
  const refused = { ...recipe, model: { ...graph, output: 'x1' } }
  let failed = false
  try { validation.parseMergeRecipe(refused) } catch { failed = true }
  assert(failed, 'a bad output reference')

  const result = validation.parseMergeAnalysisResult({ ...compare(), key: 'abc', tag: 'e/a' })
  assert(result.kind === 'compare' && result.keys.length === 4 && !('key' in result), 'engine extras are dropped')
  const presets = validation.parseMergePresets({
    schemaVersion: 1, kind: 'merge-presets',
    presets: [{ id: '3f2b8a52-6c0e-4c63-9a51-1d4f3d2b7a10', name: 'Late B', architecture: 'krea2', component: 'model', weights: setBand(view, emptyWeights(view, 0), 'late', 1), createdAt: 1 }],
  })
  assert(presets.presets.length === 1)
  assert(validation.parseMergeAnalysisSpec({ kind: 'decompose', component: 'model', target: 'M', parents: ['A', 'B'], base: 'C', sample: 0.25 }).kind === 'decompose')
  assert(validation.parseMergePlot({
    id: '9a1c5e07-2b64-4f0d-8c3a-7e5d1b9f4a22', name: 'XY', createdAt: 1, base: null, x: { kind: 'default', node: null, target: null, values: [0.2, 0.4], label: 'α' }, y: null, prompts: ['p1'],
    status: 'running', error: null, cells: [{ x: 0, y: 0, candidate: 'c1' }],
  }).cells.length === 1)
})
