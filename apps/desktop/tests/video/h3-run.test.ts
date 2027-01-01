import { test } from 'bun:test'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { h3Clip } from '../../src/lib/video/h3.ts'
import type { H3Tuning } from '../../src/lib/video/types.ts'
import { planH3Run, runH3Clip } from '../../src/server/video/h3.ts'
import { runH3Spec } from '../../src/server/h3/run-shot.ts'
import { TEST_CATALOG } from '../support/settings.ts'
import { decodeRgba, encodeRgba, fitToCanvas, flattenOnGrey, type Rgba } from '../../src/server/cutout/index.ts'

/** One H3 run end to end with fake services: what it asks the media service for, by job id. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const tuning: H3Tuning = { mode: 'quality', quality: 'draft', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [], seed: 7, checkpoint: null }
// the media service takes job ids of letters, digits, "_", "-" and "." only (infrastructure/media/lib/ffmpeg/names.ts)
const MEDIA_ID = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}$/

test('a bounded H3 experiment does not retry or free a worker after OOM', async () => {
  let calls = 0, frees = 0
  let message = ''
  try {
    await runH3Spec({ workflow: 'minimax-h3-orbit-depth', prompt: 'test', params: { length: 73 }, files: {}, stages: [] }, {},
      { workspaceId: 'w', jobId: 'experiment', signal: new AbortController().signal, progress: () => {}, retryOutOfMemory: false },
      { support: async () => {}, engine: async () => ({ lane: 'comfyui-video', service: 'comfyui-video', dedicated: true }), run: async () => { calls++; throw new Error('CUDA out of memory') }, free: async () => { frees++ } })
  } catch (error) { message = error instanceof Error ? error.message : String(error) }
  assert(message.includes('out of memory') && calls === 1 && frees === 0, `calls=${calls} frees=${frees} error=${message}`)
})

test('a run whose own id holds colons (Scratch\'s `video:take:<id>`) gives its media steps ids the media service takes', async () => {
  const mediaIds: string[] = []
  const clip = { ...h3Clip('frames', 5, { width: 1344, height: 768 }), continueFrom: { key: 'clip', audio: true } }
  const result = await runH3Clip(
    { clip, tuning, prompt: 'words', media: { clip: { bytes: new Uint8Array([1, 2, 3]), name: 'clip.mp4', type: 'video/mp4' } } },
    { workspaceId: 'w', jobId: 'video:take:01a1', signal: new AbortController().signal, progress: () => {} },
    {
      declaration: async () => engineRegistry(TEST_CATALOG).videoDeclaration('minimax-h3'),
      support: async () => {},
      engine: async () => ({ lane: 'comfyui-video', service: 'comfyui-video' as const, dedicated: true }),
      run: async () => ({ bytes: new Uint8Array([4, 5, 6]), mime: 'video/mp4' }),
      level: async (bytes, options) => { mediaIds.push(options.jobId); return bytes },
      media: {
        run: async (spec, _inputs, options) => { mediaIds.push(options.jobId); return spec.op === 'probe' ? { outputs: [], probe: { durationMs: 5000, video: { width: 1344, height: 768, fps: 24, frames: 124 } } as never } : { outputs: [] } },
        download: async () => new Response(new Uint8Array([9])).body!,
        cleanup: async () => {},
      },
    },
  )
  assert(result.bytes.join() === '4,5,6', 'the levelled clip comes back')
  assert(mediaIds.length === 3 && mediaIds.every((id) => MEDIA_ID.test(id)), JSON.stringify(mediaIds))
  assert(new Set(mediaIds).size === 3, 'each media step has its own id')
})

test('a run that runs out of GPU memory frees the service that runs video and is tried once more under its own id; another failure stands', async () => {
  const jobs: string[] = []
  const freed: string[] = []
  let failures = 1
  const deps = {
    declaration: async () => engineRegistry(TEST_CATALOG).videoDeclaration('minimax-h3'),
    support: async () => {},
    // one GPU: video work runs on the image engine, which is the one freed
    engine: async () => ({ lane: 'comfyui-video' as const, service: 'comfyui' as const, dedicated: false }),
    run: async (input: { jobId: string }) => {
      jobs.push(input.jobId)
      if (failures-- > 0) throw new Error('Generation failed in SamplerCustomAdvanced: CUDA out of memory. Tried to allocate 1.60 GiB.')
      return { bytes: new Uint8Array([7]), mime: 'video/mp4' }
    },
    free: async (service: 'comfyui' | 'comfyui-video') => { freed.push(service) },
    level: async (bytes: Uint8Array) => bytes,
  }
  const hooks = { workspaceId: 'w', jobId: 'video:take:02', signal: new AbortController().signal, progress: () => {} }
  const input = { clip: h3Clip('frames', 5, { width: 1344, height: 768 }), tuning, prompt: 'words', media: {} }
  const result = await runH3Clip(input, hooks, deps as never)
  assert(result.bytes.join() === '7' && freed.join() === 'comfyui' && jobs.length === 2 && jobs[0] !== jobs[1], JSON.stringify({ jobs, freed }))
  failures = 2
  let refused = false
  try { await runH3Clip(input, hooks, deps as never) } catch { refused = true }
  assert(refused, 'a second out-of-memory failure is the run\'s failure')
})

const declaration = () => engineRegistry(TEST_CATALOG).videoDeclaration('minimax-h3')
const MERGE = 'creator/h3_merge_bf16.safetensors'

test('a checkpoint loads in place of the mode\'s model: its stage is not fetched, the LoRA stage is, and the recipe names the checkpoint', () => {
  const engine = declaration()
  const clip = h3Clip('frames', 5, { width: 1344, height: 768 })
  const own = planH3Run(engine, clip, { ...tuning, mode: 'turbo' })
  const mode = engine.modes!.find((item) => item.id === 'turbo')!
  assert(own.params.model === mode.frames.model && own.recipe.model === mode.frames.model && own.stages.includes(mode.frames.stage), 'the mode\'s own model without a checkpoint')
  const chosen = planH3Run(engine, clip, { ...tuning, mode: 'turbo', checkpoint: MERGE })
  assert(chosen.params.model === MERGE && chosen.recipe.model === MERGE, JSON.stringify(chosen.params.model))
  assert(!chosen.stages.includes(mode.frames.stage) && chosen.stages.includes(mode.frames.lora!.stage) && chosen.stages.includes(engine.supportStage), JSON.stringify(chosen.stages))
  assert(chosen.params.loras && JSON.stringify(chosen.params.loras).includes(mode.frames.lora!.name), 'the mode\'s LoRA stays')
  const refs = planH3Run(engine, h3Clip('references', 5, { width: 1344, height: 768 }), { ...tuning, checkpoint: MERGE })
  assert(refs.params.model === MERGE && !refs.stages.includes(engine.modes![0]!.references.stage))
})

test('VSA sparse attention is dropped with a checkpoint (it works only with FastH3\'s own weights); Sol-Attn stays', () => {
  const engine = declaration()
  const clip = h3Clip('frames', 5, { width: 1344, height: 768 })
  const fast = planH3Run(engine, clip, { ...tuning, mode: 'fast' })
  assert('sparse_vsa' in fast.params, 'FastH3 runs VSA')
  const chosen = planH3Run(engine, clip, { ...tuning, mode: 'fast', checkpoint: MERGE })
  assert(!('sparse_vsa' in chosen.params) && !('sparse_start' in chosen.params), JSON.stringify(Object.keys(chosen.params)))
  const sol = planH3Run(engine, clip, { ...tuning, mode: 'fast', checkpoint: MERGE, sparse: { method: 'sol-attn', value: 0.5, start: 0.2, end: 1 } })
  assert(sol.params.sparse_tau === 0.5)
  // VSA on a references clip is refused for FastH3 weights, not for a checkpoint
  planH3Run(engine, h3Clip('references', 5, { width: 1344, height: 768 }), { ...tuning, checkpoint: MERGE, sparse: { method: 'vsa', value: 10, start: 0.2, end: 1 } })
})

test('a chosen checkpoint runs as its converted copy: the run waits for it, shows its progress and submits the copy\'s name', async () => {
  const stages: string[] = []
  const reported: string[] = []
  const submitted: Record<string, unknown>[] = []
  const input = { clip: h3Clip('frames', 5, { width: 1344, height: 768 }), tuning: { ...tuning, checkpoint: MERGE }, prompt: 'words', media: {} }
  const result = await runH3Clip(input, { workspaceId: 'w', jobId: 'video:take:03', signal: new AbortController().signal, progress: (stage, value) => { reported.push(`${stage}${value ? ` ${value.value}/${value.max}` : ''}`) } }, {
    declaration: async () => declaration(),
    support: async (list) => { stages.push(...list) },
    engine: async () => ({ lane: 'comfyui-video', service: 'comfyui-video' as const, dedicated: true }),
    modelCopy: async (name, options) => {
      assert(name === MERGE)
      options.report({ stage: 'Converting h3_merge_bf16', progress: { value: 5, max: 10, unit: 'bytes' } })
      return 'creator/h3_merge_bf16_int8_convrot.safetensors'
    },
    run: async (request) => { submitted.push(request.params); return { bytes: new Uint8Array([1]), mime: 'video/mp4' } },
    level: async (bytes) => bytes,
  } as never)
  assert(reported.includes('Converting h3_merge_bf16 5/10'), JSON.stringify(reported))
  assert(submitted[0]!.model === 'creator/h3_merge_bf16_int8_convrot.safetensors', JSON.stringify(submitted[0]))
  assert(!stages.includes(declaration().modes![0]!.frames.stage), JSON.stringify(stages))
  assert(result.recipe.model === MERGE, 'the recipe keeps the choice, so a replay converts the same way')
})

test('a run with no checkpoint asks for no copy', async () => {
  let asked = false
  await runH3Clip({ clip: h3Clip('frames', 5, { width: 1344, height: 768 }), tuning, prompt: 'words', media: {} }, { workspaceId: 'w', jobId: 'video:take:04', signal: new AbortController().signal, progress: () => {} }, {
    declaration: async () => declaration(), support: async () => {}, engine: async () => ({ lane: 'comfyui-video', service: 'comfyui-video' as const, dedicated: true }),
    modelCopy: async (name) => { asked = true; return name },
    run: async () => ({ bytes: new Uint8Array([1]), mime: 'video/mp4' }), level: async (bytes) => bytes,
  } as never)
  assert(!asked)
})

// ---- pictures fitted to a canvas, and cutouts laid on grey ------------------------------------

/** A picture of `width`×`height` whose pixel at (x, y) is `colour(x, y)`. */
function paint(width: number, height: number, colour: (x: number, y: number) => [number, number, number, number]): Rgba {
  const data = new Uint8Array(width * height * 4)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) data.set(colour(x, y), (y * width + x) * 4)
  return { width, height, data }
}
const pixelOf = (picture: Rgba, x: number, y: number): number[] => [...picture.data.slice((y * picture.width + x) * 4, (y * picture.width + x) * 4 + 4)]
/** The PNG fitted to a canvas, decoded again. */
const fittedOf = (picture: Rgba, canvas: { width: number; height: number }, mode?: 'cover' | 'contain'): Rgba => decodeRgba(fitToCanvas(encodeRgba(picture), canvas, mode))!

test('a picture is fitted to a canvas by cover: cropped to the canvas ratio about its centre, scaled down, and opaque', () => {
  // three bands: the centre 4×4 of this 8×4 picture is all green
  const bands = paint(8, 4, (x) => x < 2 ? [255, 0, 0, 255] : x < 6 ? [0, 255, 0, 255] : [0, 0, 255, 255])
  const cropped = fittedOf(bands, { width: 4, height: 4 })
  assert(cropped.width === 4 && cropped.height === 4 && pixelOf(cropped, 0, 0).join() === '0,255,0,255' && pixelOf(cropped, 3, 3).join() === '0,255,0,255', JSON.stringify(pixelOf(cropped, 0, 0)))
  // scaled down to the canvas's shape: 8×8 becomes 4×2, the whole of it red
  const red = fittedOf(paint(8, 8, () => [255, 0, 0, 255]), { width: 4, height: 2 })
  assert(red.width === 4 && red.height === 2 && pixelOf(red, 2, 1).join() === '255,0,0,255', JSON.stringify([red.width, red.height]))
  // a transparent picture comes out opaque, its transparency grey
  const clear = fittedOf(paint(4, 4, () => [255, 0, 0, 0]), { width: 4, height: 4 })
  assert(pixelOf(clear, 1, 1).join() === '128,128,128,255', JSON.stringify(pixelOf(clear, 1, 1)))
})

test('a picture too small to cover its canvas is letterboxed on grey at its own size, never scaled up; contain fits a picture inside the canvas', () => {
  const small = fittedOf(paint(2, 2, () => [0, 0, 200, 255]), { width: 6, height: 4 })
  assert(small.width === 6 && small.height === 4, JSON.stringify([small.width, small.height]))
  assert(pixelOf(small, 0, 0).join() === '128,128,128,255' && pixelOf(small, 2, 1).join() === '0,0,200,255' && pixelOf(small, 3, 2).join() === '0,0,200,255' && pixelOf(small, 5, 3).join() === '128,128,128,255', 'the picture sits in the middle, on grey')
  const wide = fittedOf(paint(8, 8, () => [255, 0, 0, 255]), { width: 4, height: 2 }, 'contain')
  assert(wide.width === 4 && wide.height === 2 && pixelOf(wide, 0, 0).join() === '128,128,128,255' && pixelOf(wide, 1, 0).join() === '255,0,0,255', 'contain scales the whole picture in and centres it')
})

test('a cutout is laid on neutral grey before it goes up: transparent pixels grey, the rest as they are, partial ones mixed', () => {
  const cutout = paint(2, 1, (x) => x === 0 ? [255, 0, 0, 255] : [0, 0, 0, 0])
  const flat = decodeRgba(flattenOnGrey(encodeRgba(cutout)))!
  assert(pixelOf(flat, 0, 0).join() === '255,0,0,255' && pixelOf(flat, 1, 0).join() === '128,128,128,255', JSON.stringify([pixelOf(flat, 0, 0), pixelOf(flat, 1, 0)]))
  const half = decodeRgba(flattenOnGrey(encodeRgba(paint(1, 1, () => [255, 255, 255, 128]))))!
  assert(pixelOf(half, 0, 0).join() === '192,192,192,255', JSON.stringify(pixelOf(half, 0, 0)))
  let refused = false
  try { flattenOnGrey(new Uint8Array([1, 2, 3])) } catch (error) { refused = error instanceof Error && error.message.includes('8-bit PNG') }
  assert(refused, 'bytes that are not a PNG are refused')
})
