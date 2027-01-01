import { test } from 'bun:test'
import type { MergeRegionAttribution, MergeTraceHeader } from '../../src/plugins/model-studio/contracts/merge.ts'
import { architectureView, discoverBlocks } from '../../src/plugins/model-studio/domain/merge/architectures.ts'
import {
  decodeTrace, leafModules, maskGrid, moduleCell, moduleMap, rankedCells, regionAttribution, relativeMap, selectionModules, traceCells, traceContrast, traceSpec,
  weightsFromActivation,
} from '../../src/plugins/model-studio/domain/merge/trace.ts'
import { f32ToF16 } from '../../src/plugins/model-studio/domain/trace.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const close = (a: number, b: number, eps = 1e-3) => assert(Math.abs(a - b) <= eps * Math.max(1, Math.abs(b)), `${a} != ${b}`)

const keys = ['first.weight', 'last.linear.weight']
for (const n of [0, 1]) {
  for (const name of ['wq', 'wk', 'wv', 'wo', 'gate']) keys.push(`blocks.${n}.attn.${name}.weight`)
  for (const name of ['gate', 'up', 'down']) keys.push(`blocks.${n}.mlp.${name}.weight`)
  keys.push(`blocks.${n}.mod.lin.weight`)
}
const view = architectureView('krea2', 'model', discoverBlocks('krea2', 'model', keys))

/**
 * A tiny trace of a two-block Krea 2: grid 2 × 2, two step buckets, five modules of which four have maps (in the header's order).
 * Maps (bucket 0 | bucket 1): block.0 attn.wq all 1 | all 1; block.0 mlp.down [4,0,0,0] | [2,0,0,0]; block 0 itself all 1;
 * block.1 mlp.down all 2; block.1 attn.wk has none.
 */
function tiny(): { header: MergeTraceHeader; bin: Uint8Array } {
  const header: MergeTraceHeader = {
    v: 1, render: 'r1', arch: 'krea2', grid: 2, buckets: 2, steps: 8, width: 1024, height: 1024, tokens: { h: 2, w: 2 },
    modules: [
      { name: 'blocks.0.attn.wq', kind: 'linear', energy: [2, 4], gain: [1, 1], map: 0 },
      { name: 'blocks.0.mlp.down', kind: 'linear', energy: [1, 1], gain: [1, 1], map: 1 },
      { name: 'blocks.0', kind: 'block', energy: [1, 1], gain: [0.5, 0.5], map: 2 },
      { name: 'blocks.1.mlp.down', kind: 'linear', energy: [4, 8], gain: [1, 1], map: 3 },
      { name: 'blocks.1.attn.wk', kind: 'linear', energy: [2, 2], gain: [1, 1], map: -1 },
    ],
  }
  const maps = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [4, 0, 0, 0, 2, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [2, 2, 2, 2, 2, 2, 2, 2],
  ].flat()
  const bin = new Uint8Array(maps.length * 2)
  const data = new DataView(bin.buffer)
  maps.forEach((value, i) => data.setUint16(i * 2, f32ToF16(value), true))
  return { header, bin }
}

test('the trace spec names the repeated main blocks of an architecture', () => {
  const krea = traceSpec('krea2', { grid: 32, buckets: 4 })
  assert(krea.v === 1 && krea.grid === 32 && krea.buckets === 4)
  assert(JSON.stringify(krea.modules) === JSON.stringify(['^blocks\\.\\d+\\.']) && JSON.stringify(krea.blocks) === JSON.stringify(['^blocks\\.\\d+$']))
  const flux = traceSpec('flux1', { grid: 16, buckets: 2 })
  assert(flux.modules.length === 2 && flux.blocks.includes('^single_blocks\\.\\d+$') && flux.blocks.includes('^double_blocks\\.\\d+$'))
  assert(traceSpec('qwen-image-2.1', { grid: 8, buckets: 1 }).blocks[0] === '^transformer_blocks\\.\\d+$')
  assert(traceSpec('sdxl', { grid: 8, buckets: 1 }).blocks.includes('^middle_block$'))
  let refused = false
  try { traceSpec('generic', { grid: 8, buckets: 1 }) } catch { refused = true }
  assert(refused, 'generic cannot be traced')
})

test('decodeTrace reads the maps module after module, bucket after bucket', () => {
  const { header, bin } = tiny()
  const trace = decodeTrace(header, bin)
  assert(trace.maps.length === 32)
  const mlp = moduleMap(trace, 1, 0)
  assert(mlp && mlp.length === 4 && mlp[0] === 4 && mlp[1] === 0)
  assert(moduleMap(trace, 1, 1)![0] === 2)
  assert(moduleMap(trace, 4, 0) === null, 'a module without a map has none')
  assert(moduleMap(trace, 0, 2) === null, 'a bucket past the last has none')
  let failed = false
  try { decodeTrace(header, bin.subarray(0, 10)) } catch { failed = true }
  assert(failed, 'a short file throws')
})

test('modules fall into the block and element they belong to', () => {
  assert(JSON.stringify(moduleCell(view, 'blocks.3.mlp.down')) === 'null', 'block 3 is not in this model')
  const a = moduleCell(view, 'blocks.1.attn.wk')
  assert(a?.block === 'block.1' && a.element === 'attn_qk', JSON.stringify(a))
  assert(moduleCell(view, 'blocks.0.attn.wv')?.element === 'attn_v')
  assert(moduleCell(view, 'blocks.0.attn.gate')?.element === 'attn_out')
  assert(moduleCell(view, 'blocks.1.mlp.up')?.element === 'mlp')
  const block = moduleCell(view, 'blocks.0', 'block')
  assert(block?.block === 'block.0' && block.element === '')
  assert(moduleCell(view, 'blocks.1.attn.wq')?.block === 'block.1', 'block 1 is not block 10')
})

test('cells sum their modules, each against the average of its element over the blocks', () => {
  const { header } = tiny()
  const all = traceCells(view, header, null)
  close(all.cells['block.0'].attn_qk.energy, 3)
  close(all.cells['block.0'].mlp.energy, 1)
  close(all.cells['block.1'].mlp.energy, 6)
  close(all.cells['block.1'].attn_qk.energy, 2)
  close(all.max.energy, 6)
  // attn_qk averages 2.5 over the blocks, mlp 3.5
  close(all.cells['block.0'].attn_qk.relative, 1.2)
  close(all.cells['block.1'].mlp.relative, 6 / 3.5)
  close(all.cells['block.1'].mlp.strength, 1)
  close(all.cells['block.0'].attn_qk.strength, 1.2 / (6 / 3.5))
  assert(all.baseline === null)
  close(all.blocks['block.0'].gain, 0.5, 1e-6)
  close(all.blocks['block.0'].energy, 1)
  close(all.blocks['block.1'].energy, 4, 1e-6)
  assert(all.unmatched.length === 0)
  const late = traceCells(view, header, 1)
  close(late.cells['block.0'].attn_qk.energy, 4)
  close(late.cells['block.1'].mlp.energy, 8)
})

test('a mask picture becomes a coverage grid', () => {
  const data = new Uint8Array(16)
  for (const [x, y] of [[0, 0], [1, 0], [0, 1], [1, 1]]) data[y * 4 + x] = 255
  const grid = maskGrid({ width: 4, height: 4, channels: 1, data }, 2)
  assert(grid.length === 4 && grid[0] === 1 && grid[1] === 0 && grid[2] === 0 && grid[3] === 0)
  const rgba = new Uint8Array(4 * 4 * 4).fill(0)
  rgba[0] = 255
  close(maskGrid({ width: 4, height: 4, channels: 4, data: rgba }, 1)[0], 1 / 16)
})

test('a region splits the work inside from the work outside', () => {
  const { header, bin } = tiny()
  const trace = decodeTrace(header, bin)
  const mask = Float32Array.from([1, 0, 0, 0])
  const all = regionAttribution(view, trace, mask, { mask: 'm1', bucket: null })
  assert(all.render === 'r1' && all.mask === 'm1' && all.bucket === null)
  // every map against its own average: [4,0,0,0] and [2,0,0,0] are both four times their average in the region
  const mlp = all.cells['block.0'].mlp
  close(mlp.inside, 4)
  close(mlp.outside, 0)
  close(mlp.share, 1)
  const attn = all.cells['block.0'].attn_qk
  close(attn.inside, 1)
  close(attn.outside, 1)
  close(attn.share, 0.5)
  close(all.blocks['block.0'].inside, 1, 1e-6)
  close(all.blocks['block.1'].share, 0.5)
  const first = regionAttribution(view, trace, mask, { mask: 'm1', bucket: 0 })
  close(first.cells['block.0'].mlp.inside, 4)
  // a half-covered cell counts half
  const soft = regionAttribution(view, trace, Float32Array.from([0.5, 0, 0, 0]), { mask: 'm2', bucket: 0 })
  close(soft.cells['block.0'].mlp.inside, 4)
  let empty = false
  try { regionAttribution(view, trace, new Float32Array(4), { mask: 'm3', bucket: null }) } catch { empty = true }
  assert(empty, 'an empty region throws')
  let wrong = false
  try { regionAttribution(view, trace, new Float32Array(9), { mask: 'm3', bucket: null }) } catch { wrong = true }
  assert(wrong, 'a mask of another size throws')
})

test('cells are ranked and taken as weights', () => {
  const { header, bin } = tiny()
  const cells = traceCells(view, header, null)
  const ranked = rankedCells(view, cells)
  assert(ranked[0].block === 'block.1' && ranked[0].element === 'mlp' && ranked[0].score === 1)
  assert(ranked.length === 4)

  const top = weightsFromActivation(view, cells, { top: 1, threshold: null, value: 1, rest: 0 })
  assert(top.default === 0 && top.matrix['block.1'].mlp === 1)
  assert(top.matrix['block.0'].mlp === 0 && top.matrix['block.1'].attn_qk === 0 && top.matrix['block.0'].attn_v === 0)

  // no top and no threshold: the cells at least half as strong as the best
  const half = weightsFromActivation(view, cells, { top: null, threshold: null, value: 1, rest: 0.25 })
  assert(half.default === 0.25 && half.matrix['block.1'].mlp === 1 && half.matrix['block.0'].attn_qk === 1)
  assert(half.matrix['block.0'].mlp === 0.25 && half.matrix['block.1'].attn_qk === 0.25)

  const soft = weightsFromActivation(view, cells, { top: null, threshold: 0.1, value: 1, rest: 0, soft: true })
  close(soft.matrix['block.0'].attn_qk, 1.2 / (6 / 3.5))
  close(soft.matrix['block.1'].mlp, 1)

  // a region: what it needs beyond the rest of the picture
  const region: MergeRegionAttribution = regionAttribution(view, decodeTrace(header, bin), Float32Array.from([1, 0, 0, 0]), { mask: 'm1', bucket: null })
  const regional = rankedCells(view, region)
  assert(regional[0].block === 'block.0' && regional[0].element === 'mlp' && regional[0].score === 1)
  const taken = weightsFromActivation(view, region, { top: 1, threshold: null, value: 0.8, rest: 0 })
  assert(taken.matrix['block.0'].mlp === 0.8 && taken.matrix['block.1'].mlp === 0 && taken.matrix['block.0'].attn_qk === 0)
})

test('a baseline trace shows where this one works differently', () => {
  const { header } = tiny()
  const baseline: MergeTraceHeader = {
    ...header, render: 'r0',
    modules: header.modules.map((module) => module.name === 'blocks.1.mlp.down' ? { ...module, energy: [2, 4] } : module),
  }
  const contrast = traceContrast(view, header, baseline, null)
  assert(contrast.baseline === 'r0')
  close(contrast.cells['block.1'].mlp.relative, 2)
  close(contrast.cells['block.0'].attn_qk.relative, 1)
  close(contrast.cells['block.1'].mlp.strength, 1)
  assert(contrast.cells['block.0'].mlp.strength === 0 && contrast.cells['block.0'].attn_qk.strength === 0)
  const ranked = rankedCells(view, contrast).filter((cell) => cell.score > 0)
  assert(ranked.length === 1 && ranked[0].block === 'block.1' && ranked[0].element === 'mlp')
  const taken = weightsFromActivation(view, contrast, { top: null, threshold: null, value: 1, rest: 0 })
  assert(taken.matrix['block.1'].mlp === 1 && taken.matrix['block.0'].attn_qk === 0)
  let other = false
  try { traceContrast(view, header, { ...baseline, arch: 'flux1' }, null) } catch { other = true }
  assert(other, 'another architecture throws')
})

test('wrappers and blocks are not leaves; maps are measured against their own average', () => {
  const { header, bin } = tiny()
  const wrapped: MergeTraceHeader = { ...header, modules: [...header.modules, { name: 'blocks.0.attn', kind: 'attention', energy: [1, 1], gain: [1, 1], map: -1 }] }
  const leaves = leafModules(wrapped).map((index) => wrapped.modules[index].name)
  assert(leaves.join() === 'blocks.0.attn.wq,blocks.0.mlp.down,blocks.1.mlp.down,blocks.1.attn.wk', leaves.join())
  const trace = decodeTrace(header, bin)
  // block.0's leaves with maps: attn.wq (all 1) and mlp.down ([4,0,0,0] | [2,0,0,0]), each against its own average
  const block0 = selectionModules(view, header, { block: 'block.0', element: null })
  assert(block0.length === 2)
  const map = relativeMap(trace, block0, null)!
  close(map[0], 2.5)
  close(map[1], 0.5)
  // the whole model: every leaf with a map
  assert(selectionModules(view, header, { block: null, element: null }).length === 3)
  assert(relativeMap(trace, [], null) === null)
})
