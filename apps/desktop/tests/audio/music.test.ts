import { test } from 'bun:test'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { runMusic } from '../../src/server/audio/music.ts'
import type { RunWorkflowInput } from '../../src/server/comfy/run.ts'
import { TEST_CATALOG } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const request = { caption: 'Global Metadata: pop', lyrics: '[verse]\nla', seconds: 120, seed: 7 }
const engine = engineRegistry(TEST_CATALOG).audioDeclaration('minimax-music3')

/** One song with fake services: the stages asked for, the copy asked for and what the workflow was sent. */
async function song(tuning: { model: string | null; steps: number | null; cfg: number | null }, seconds = 120) {
  const stages: string[][] = []
  const copies: string[] = []
  const runs: RunWorkflowInput[] = []
  const progress: string[] = []
  const result = await runMusic({ request: { ...request, seconds }, tuning }, { workspaceId: 'w', jobId: 'music:1', signal: new AbortController().signal, progress: (stage) => progress.push(stage) }, {
    declaration: async () => engine,
    support: async (wanted) => { stages.push([...wanted]) },
    copy: async (name) => { copies.push(name); return `${name}.int8-convrot.safetensors` },
    engine: async () => ({ lane: 'comfyui', service: 'comfyui' }),
    run: async (input) => { runs.push(input); input.onProgress?.({ stage: 'Sampling', value: 1, max: 30 }); return { bytes: new Uint8Array([0x66, 0x4c, 0x61, 0x43, 1]), mime: 'audio/flac' } },
  })
  return { result, stages, copies, runs, progress }
}

test('a song runs the engine\'s sampling and own model on the image lane, as audio, and keeps the file as ComfyUI wrote it', async () => {
  const { result, stages, copies, runs, progress } = await song({ model: null, steps: null, cfg: null })
  assert(stages.length === 1 && stages[0].join() === 'minimax-music3,minimax-music3-model', stages.join())
  assert(copies.length === 0, 'the engine\'s own model is pinned as it runs')
  const run = runs[0]
  assert(run.lane === 'comfyui' && run.output === 'audio' && run.workflow === 'minimax-music3' && run.jobId === 'music:1')
  const p = run.params
  assert(p.steps === 30 && p.cfg === 1.7 && p.sampler === 'euler' && p.scheduler === 'simple' && p.encoder_cfg === 1.7 && p.top_k === 50 && p.seconds === 120 && p.seed === 7 && !('model' in p), JSON.stringify(p))
  assert(result.ext === 'flac' && result.mime === 'audio/flac' && result.bytes.length === 5)
  assert(result.recipe.steps === 30 && result.recipe.cfg === 1.7 && result.recipe.model === 'minimax_music3_dit_fp16.safetensors' && result.recipe.seconds === 120, JSON.stringify(result.recipe))
  assert(progress[0] === 'Fetching models' && progress.includes('Sampling'), progress.join())
})

test('seconds are clamped to the engine\'s bounds, and the tuning\'s steps and cfg win over the engine\'s', async () => {
  const long = await song({ model: null, steps: 12, cfg: 3 }, 900)
  assert(long.runs[0].params.seconds === 300 && long.result.recipe.seconds === 300)
  assert(long.runs[0].params.steps === 12 && long.runs[0].params.cfg === 3 && long.result.recipe.steps === 12 && long.result.recipe.cfg === 3)
  const short = await song({ model: null, steps: null, cfg: null }, 2)
  assert(short.runs[0].params.seconds === 10)
})

test('a chosen model runs under the copy\'s name, and its own stage is not fetched', async () => {
  const { stages, copies, runs, result } = await song({ model: 'music/mine_bf16.safetensors', steps: null, cfg: null })
  assert(stages[0].join() === 'minimax-music3', 'only the support files')
  assert(copies.join() === 'music/mine_bf16.safetensors')
  assert(runs[0].params.model === 'music/mine_bf16.safetensors.int8-convrot.safetensors')
  assert(result.recipe.model === 'music/mine_bf16.safetensors', 'the song records the model it was told to use')
})
