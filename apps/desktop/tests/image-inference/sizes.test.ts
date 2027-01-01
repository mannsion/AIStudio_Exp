import { test } from 'bun:test'
import { engineSizes, autoSize, generationSizes, resolveImageSize, sizeAtModelScale, type EngineSizes } from '../../src/lib/image-inference/config.ts'
import { editOutput } from '../../src/lib/image-inference/plan.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { TEST_CATALOG } from '../support/settings.ts'
import type { ModelSizes } from '../../../../../infrastructure/weightroom/packages/core/src/sizes.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function assertEquals(actual: unknown, expected: unknown) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `${JSON.stringify(actual)} is not ${JSON.stringify(expected)}`)
}

function throws(operation: () => unknown) {
  try { operation() } catch { return }
  throw new Error('Expected operation to throw')
}

const bounds = { min: 256, max: 4096, multiple: 8 }

const qwenSizes: ModelSizes = {
  native: [2048, 2048],
  sizes: [[2048, 2048], [2400, 1792], [1792, 2400]],
  multipleOf: 16, edge: null, megapixels: null,
  from: 'family', basis: 'Qwen-Image 2.1 family', sources: [],
}

test('resolveImageSize: request > session override > model native; no size known is a clear error', () => {
  // request wins over everything
  const fromRequest = resolveImageSize({ width: 1000, height: 1000 }, { width: 1500, height: 1500 }, qwenSizes, bounds, 'Qwen-Image 2.1')
  assert(fromRequest.width === 1008 && fromRequest.height === 1008, `snapped to multipleOf 16: ${JSON.stringify(fromRequest)}`)

  // session override wins when no explicit request
  const fromOverride = resolveImageSize(undefined, { width: 1500, height: 1500 }, qwenSizes, bounds, 'Qwen-Image 2.1')
  assert(fromOverride.width === 1504 && fromOverride.height === 1504, JSON.stringify(fromOverride))

  // model native wins when neither request nor override is given
  const fromNative = resolveImageSize(undefined, undefined, qwenSizes, bounds, 'Qwen-Image 2.1')
  assert(fromNative.width === 2048 && fromNative.height === 2048)

  // no size known anywhere: a clear error, never a bundled default
  throws(() => resolveImageSize(undefined, undefined, null, bounds, 'Some Model'))
  try { resolveImageSize(undefined, undefined, null, bounds, 'Some Model') }
  catch (error) { assert(error instanceof Error && error.message.includes('Some Model'), String(error)) }
})

test('resolveImageSize rejects sizes outside the policy bounds or the model\'s own edge/megapixels range', () => {
  throws(() => resolveImageSize({ width: 100, height: 100 }, undefined, qwenSizes, bounds, 'Qwen-Image 2.1'))
  const withEdge: ModelSizes = { ...qwenSizes, edge: { min: 512, max: 2048 } }
  throws(() => resolveImageSize({ width: 3000, height: 3000 }, undefined, withEdge, bounds, 'Qwen-Image 2.1'))
})

test('autoSize picks the listed size closest to the given aspect, portrait first on ties', () => {
  const portraitFirst: ModelSizes = { ...qwenSizes, sizes: [[1792, 2400], [2048, 2048], [2400, 1792]] }
  const picked = autoSize(portraitFirst, '2:3', 'Qwen-Image 2.1')
  assert(picked.width === 1792 && picked.height === 2400, JSON.stringify(picked))

  // square aspect picks the square size
  const square = autoSize(portraitFirst, '1:1', 'Qwen-Image 2.1')
  assert(square.width === 2048 && square.height === 2048, JSON.stringify(square))

  throws(() => autoSize(null, '2:3', 'Some Model'))
})

test('engineSizes: an engine\'s megapixels make its default size and lead the list; the model\'s full sizes stay listed; engines without one keep them', () => {
  const capped = { performance: { megapixels: 1 } }
  const scaled = engineSizes(qwenSizes, capped)!
  assert(JSON.stringify(scaled.native) === '[1024,1024]', JSON.stringify(scaled.native))
  // 2400×1792 is 4.1 MP: ×0.494, sides snapped down to the model's 16
  // the 1 MP sizes first (the default class), then the model's own full sizes, which stay a choice
  assert(JSON.stringify(scaled.sizes) === '[[1024,1024],[1184,880],[880,1184],[2048,2048],[2400,1792],[1792,2400]]' && scaled.quick === 3, JSON.stringify(scaled.sizes))
  assert(scaled.basis === 'Qwen-Image 2.1 family, 1 MP by default on this engine' && scaled.megapixels === null, scaled.basis)
  const run = resolveImageSize(undefined, undefined, scaled, bounds, 'Qwen-Image 2.1')
  assert(run.width === 1024 && run.height === 1024, 'a run with no size of its own uses the scaled native size')
  assert(resolveImageSize({ width: 2048, height: 2048 }, undefined, scaled, bounds, 'Qwen-Image 2.1').width === 2048, 'an explicit 2K size still runs')
  // no ceiling: the model's own sizes as they are, with H3's shapes added
  for (const engine of [{}, null]) {
    const same = engineSizes(qwenSizes, engine)!
    assertEquals([same.native, same.sizes, same.basis, same.quick], [qwenSizes.native, qwenSizes.sizes, qwenSizes.basis, undefined])
  }
  const small: ModelSizes = { ...qwenSizes, native: [1024, 1024], sizes: [[1024, 1024], [1152, 896]] }
  assertEquals(engineSizes(small, capped)!.sizes, small.sizes)
  assert(engineSizes(null, capped) === null)
})

test('sizeAtModelScale: a shape exactly, at the size the model draws best, within its own bounds', () => {
  const h3 = { width: 1344, height: 768 } // MiniMax H3's 16:9 canvas, 7:4
  const qwen = { native: [2048, 2048] as [number, number], multipleOf: 32, edge: null, megapixels: null }
  const krea = { native: [1024, 1024] as [number, number], multipleOf: 16, edge: { min: 1024, max: 2048 }, megapixels: null }
  const sdxl = { native: [832, 1216] as [number, number], multipleOf: 64, edge: null, megapixels: null }
  const flux = { native: [1024, 1024] as [number, number], multipleOf: 16, edge: null, megapixels: { min: 0.1, max: 2 } }
  // the area nearest the model's native, the ratio kept exactly, sides in the model's own multiple
  assertEquals(sizeAtModelScale(h3, qwen), { width: 2688, height: 1536 })
  // Krea 2's 1024 minimum side is a pixel floor for other shapes: H3's own 16:9 has enough pixels
  assertEquals(sizeAtModelScale(h3, krea), { width: 1344, height: 768 })
  assertEquals(sizeAtModelScale(h3, sdxl), { width: 1344, height: 768 })
  assertEquals(sizeAtModelScale(h3, flux), { width: 1344, height: 768 })
  // never below the shape's own size: a model with a small native still draws H3's canvas at H3's own size
  assertEquals(sizeAtModelScale(h3, { ...sdxl, native: [768, 768] }), { width: 1344, height: 768 })
  // SDXL's sides step by 64: H3's 992×992 square is drawn at 1024×1024, never 960×960 below it
  assertEquals(sizeAtModelScale({ width: 992, height: 992 }, { ...sdxl, native: [768, 768] }), { width: 1024, height: 1024 })
  assertEquals(sizeAtModelScale({ width: 992, height: 992 }, qwen), { width: 2048, height: 2048 })
  // 21:9 at H3's own 1472×640 has too few pixels for Krea 2: the next exact 21:9 size up, within its 2048 side
  const cinema = sizeAtModelScale({ width: 1472, height: 640 }, krea)!
  assert(cinema.width * 640 === cinema.height * 1472 && cinema.width * cinema.height >= 0.95 * 1024 * 1024 && cinema.width <= 2048, JSON.stringify(cinema))
  assert(sizeAtModelScale({ width: 2.39, height: 1 }, qwen) === null && sizeAtModelScale({ width: 0, height: 9 }, qwen) === null)
})

test('engineSizes: every model gets H3\'s shapes at its own size; Qwen-Image runs 16:9 at its native 2K by default', () => {
  const registry = engineRegistry(TEST_CATALOG)
  const engine = registry.imageEngine('qwen-image')
  assert(engine.defaultAspect === '16:9' && engine.performance?.megapixels === undefined, 'Qwen-Image has no 1 MP ceiling and defaults to 16:9')
  const qwen = engineSizes({ ...qwenSizes, multipleOf: 32 }, engine)!
  assertEquals(qwen.native, [2688, 1536])
  assert(qwen.basis.includes('16:9 by default'), qwen.basis)
  assertEquals(qwen.sizes, qwenSizes.sizes)
  const video = Object.fromEntries((qwen as EngineSizes).video!.map((size) => [size.aspect, [size.width, size.height]]))
  assertEquals(video, { '16:9': [2688, 1536], '9:16': [1536, 2688], '1:1': [2048, 2048], '4:3': [2304, 1728], '3:4': [1728, 2304], '3:2': [2496, 1664], '2:3': [1664, 2496], '21:9': [2944, 1280] })
  // a run with no size of its own draws the default; an explicit size still wins
  assertEquals(resolveImageSize(undefined, undefined, qwen, bounds, 'Qwen-Image 2.1'), { width: 2688, height: 1536 })
  assertEquals(resolveImageSize({ width: 2048, height: 2048 }, undefined, qwen, bounds, 'Qwen-Image 2.1'), { width: 2048, height: 2048 })
  // an engine without a default aspect keeps its model's native size
  const sdxl = engineSizes({ ...qwenSizes, native: [832, 1216], sizes: [[832, 1216]], multipleOf: 64 }, registry.imageEngine('sdxl'))!
  assertEquals(sdxl.native, [832, 1216])
  assertEquals((sdxl as EngineSizes).video!.find((size) => size.aspect === '16:9'), { aspect: '16:9', width: 1344, height: 768 })
})

test('editOutput: an edit comes out at the size or shape asked for, else the source\'s shape at the engine\'s own size', () => {
  const registry = engineRegistry(TEST_CATALOG)
  const qwen = { definition: registry.imageEngine('qwen-image'), sizes: engineSizes({ ...qwenSizes, multipleOf: 32 }, registry.imageEngine('qwen-image')) }
  const sdxl = { definition: registry.imageEngine('sdxl'), sizes: { ...qwenSizes, native: [1024, 1024] as [number, number], sizes: [], multipleOf: 64 } }
  const pasted = { width: 540, height: 768 }
  // a small pasted picture comes out sharp at the engine's own size (Qwen-Image: 2688×1536's area) in its own shape; "same" keeps its size
  assertEquals(editOutput(qwen, pasted, {}, bounds), { width: 1696, height: 2432, fit: 'scale' })
  assertEquals(editOutput(qwen, pasted, { size: 'same' }, bounds), { width: 544, height: 768, fit: 'scale' })
  // an exact size snaps to the model's 32; a new shape is extended by default, the whole source placed in the middle
  assertEquals(editOutput(qwen, pasted, { size: '1920x1080' }, bounds), { width: 1920, height: 1088, fit: 'extend', place: { width: 765, height: 1088, x: 577, y: 0 } })
  assertEquals(editOutput(qwen, pasted, { size: '16:10' }, bounds).width, 2560)
  assertEquals(editOutput(qwen, pasted, { size: '16:10', fit: 'reframe' }, bounds), { width: 2560, height: 1600, fit: 'reframe' })
  assertEquals(editOutput(qwen, pasted, { size: '16:10', fit: 'crop' }, bounds), { width: 2560, height: 1600, fit: 'crop' })
  // a square made taller gains its new space above and below instead
  assertEquals(editOutput(qwen, { width: 1024, height: 1024 }, { size: '9:16' }, bounds).place, { width: 1536, height: 1536, x: 0, y: 592 })
  // img2img engines redraw the source: a new shape is cut from its middle, never extended
  assertEquals(editOutput(sdxl, pasted, { size: '16:9' }, bounds), { width: 1344, height: 768, fit: 'crop' })
  throws(() => editOutput(sdxl, pasted, { size: '16:9', fit: 'extend' }, bounds))
  throws(() => editOutput(qwen, pasted, { size: 'huge' }, bounds))
  throws(() => editOutput(qwen, pasted, { size: '9000x100' }, bounds))
})

test('a one-size model (Krea 2 Raw, 1k) offers every common shape at its own pixel count, and those sizes run', () => {
  const krea: ModelSizes = { native: [1024, 1024], sizes: [[1024, 1024]], edge: { min: 1024, max: 2048 }, multipleOf: 16, megapixels: null, basis: 'sources' } as unknown as ModelSizes
  const offered = engineSizes(krea, { performance: undefined, defaultAspect: undefined } as never)!
  const pairs = offered.sizes.map((pair) => pair.join('x'))
  assert(pairs.includes('1360x768') && pairs.includes('768x1360') && pairs.includes('1184x880'), pairs.join(' '))
  // no shape is pushed past the model's size: H3's 16:9 is 1344×768 here, not 1792×1024
  const wide = offered.video.find((size) => size.aspect === '16:9')!
  assert(wide.width === 1344 && wide.height === 768, JSON.stringify(wide))
  assertEquals(resolveImageSize({ width: 1360, height: 768 }, null, offered, { min: 256, max: 4096, multiple: 16 }, 'Krea 2'), { width: 1360, height: 768 })
})

test('a 1024-minimum model takes H3\'s standard 16:9 (1344×768): the minimum side is a pixel floor for other shapes', () => {
  const krea: ModelSizes = { native: [1280, 1728], sizes: [[1280, 1728], [1440, 1920]], edge: { min: 1024, max: 2048 }, multipleOf: 16, megapixels: null, basis: 'assistant' } as unknown as ModelSizes
  const offered = engineSizes(krea, { performance: undefined, defaultAspect: undefined } as never)!
  assert(offered.h3.some((tier) => tier.aspect === '16:9' && tier.scale === 1 && tier.width === 1344 && tier.height === 768), JSON.stringify(offered.h3))
  assert(!offered.h3.some((tier) => tier.aspect === '21:9' && tier.scale === 1), '21:9 at 1x has too few pixels')
  assertEquals(resolveImageSize({ width: 1344, height: 768 }, null, offered, { min: 256, max: 4096, multiple: 16 }, 'Krea 2'), { width: 1344, height: 768 })
})

test('Adhit pose uses its own size bounds without changing ordinary Krea generation', () => {
  const sizes: ModelSizes = { native: [1024, 1024], sizes: [[1024, 1024]], edge: { min: 1024, max: 2048 }, multipleOf: 32, megapixels: null, basis: 'model' } as unknown as ModelSizes
  const normal = { engine: 'krea2', params: {}, sizes }
  const adhit = { ...normal, params: { krea_pose_model: 'adhit' } }
  const request = { width: 512, height: 512 }
  throws(() => resolveImageSize(request, null, generationSizes(normal), bounds, 'Krea 2'))
  assertEquals(resolveImageSize(request, null, generationSizes(adhit), bounds, 'Krea 2'), request)
  assertEquals(resolveImageSize({ width: 520, height: 520 }, null, generationSizes(adhit), bounds, 'Krea 2'), { width: 528, height: 528 })
  throws(() => resolveImageSize(request, null, generationSizes(adhit, { type: 'depth' }), bounds, 'Krea 2'))
})
