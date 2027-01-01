import { readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { uuidv7 } from '~/lib/ids'
import type { PreviewFrame } from '~/server/comfy/client'
import { withEngine, type EngineInput, type EngineOutcome } from '~/server/engine-lane/run'
import { ensureSupportStage } from '~/server/image-runs/support'
import { createPictureRunner, defaultPictureDeps, type PictureJob, type PictureResult } from '~/server/picture-jobs'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import type { StageContext, StepHandle } from '../../contracts/runner'
import { engineFailure } from '../../domain/errors'
import type { Lane } from '../../contracts/types'

/**
 * How the generation stages do their work in sight: every engine job, picture and download is a step with its progress, its words
 * and its log, and every wait observes the run's signal. Engine jobs go to Conductor's `engine` lane (src/server/engine-lane/run.ts),
 * pictures through the shared picture runner (src/server/picture-jobs: the shared image runner, the engine's own files fetched first).
 */

/** The picture runs in flight, kept across hot reloads (a cached runner would keep old catalog code; the map is state only). */
const pictures = createPictureRunner(defaultPictureDeps(processSingleton('characters.imageRuns', () => new Map())))

const message = (error: unknown) => error instanceof Error ? error.message : String(error)
const fraction = (value: number, max: number) => max > 0 ? Math.min(1, Math.max(0, value / max)) : null

/** A file name for a step's live picture: its words, lowercased, hyphens for the rest. */
const slug = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60) || 'preview'

/** How often a step's live picture is replaced, at most. */
const PREVIEW_MS = 1000

/** Writes sampler previews into the run's live folder and shows them on the step, at most once a second. */
function previewer(context: StageContext, step: StepHandle, label: string) {
  let last = 0
  let writing = false
  const name = slug(label)
  return (frame: PreviewFrame) => {
    const now = Date.now()
    if (writing || now - last < PREVIEW_MS) return
    last = now
    writing = true
    const extension = /png/i.test(frame.mime) ? 'png' : 'jpg'
    const path = `${name}.${extension}`
    void context.writeLive(path, Uint8Array.from(atob(frame.data), (char) => char.charCodeAt(0)))
      .then(() => step.preview({ path: `live/${path}`, kind: 'image', label }))
      .catch(() => {})
      .finally(() => { writing = false })
  }
}

/** Runs `work` as one step: the step ends done with `note`, or the error is thrown on (the runner records it on the step). */
export async function inStep<T>(context: StageContext, label: string, lane: Lane, work: (step: StepHandle) => Promise<T>, note?: (value: T) => string): Promise<T> {
  context.signal.throwIfAborted()
  const step = context.step(label, lane)
  try {
    const value = await work(step)
    step.done(note?.(value))
    return value
  } catch (error) {
    if (!context.signal.aborted) step.log(message(error))
    throw error
  }
}

/** How many times a stage's weights are looked at again after a fetch that could not say they were all there. */
const WEIGHT_CHECKS = 3
const WEIGHT_WAIT_MS = 3000

/**
 * Has Weightroom fetch every file of these stages of models/comfyui.json, as one visible step with its download progress, and checks
 * that each file is there before an engine starts (an engine that starts without its weights only fails later and says less).
 */
export async function fetchWeights(context: StageContext, stages: readonly string[], label = 'Fetching the models'): Promise<void> {
  await inStep(context, label, 'app', async (step) => {
    const { modelsGate } = await import('~/server/models-gate/gate')
    for (const [index, stage] of stages.entries()) {
      step.progress(index / stages.length, `Checking ${stage}`)
      for (let check = 0; ; check++) {
        context.signal.throwIfAborted()
        await ensureSupportStage(label, stage, context.signal, (value) => {
          const done = value.progress ? fraction(value.progress.value, value.progress.max) : null
          step.progress(done === null ? null : (index + done) / stages.length, `${value.stage || 'Fetching'} · ${stage}`)
        })
        const items = await modelsGate().stage(stage, false).catch(() => null)
        const missing = items?.filter((item) => item.state !== 'present') ?? null
        if (missing && !missing.length) break
        if (check >= WEIGHT_CHECKS) {
          throw new Error(missing ? `These files of the ${stage} models are not here yet: ${missing.map((item) => item.title).join('; ')}. Fetch them in Settings › Models and run again.` : `Weightroom could not say whether the ${stage} models are here. Check Weightroom and run again.`)
        }
        step.log(`Waiting for the ${stage} models to finish arriving`)
        await new Promise((resolve, reject) => {
          const timer = setTimeout(resolve, WEIGHT_WAIT_MS)
          context.signal.addEventListener('abort', () => { clearTimeout(timer); reject(context.signal.reason) }, { once: true })
        })
      }
      step.log(`${stage}: every file is here`)
    }
  })
}

export interface EngineCall {
  label: string
  engine: string
  tool: string
  card: 'fast' | 'other' | 'cpu'
  args: unknown
  inputs: readonly EngineInput[]
}

/** The last lines of the tool's own log, for a step whose job failed. */
async function logTail(out: string, lines = 12): Promise<string[]> {
  const path = join(out, 'log.txt')
  if (!(await stat(path).then((info) => info.size > 0, () => false))) return []
  return (await readFile(path, 'utf8')).split('\n').filter((line) => line.trim()).slice(-lines)
}

/**
 * One engine tool as one step on Conductor's `engine` lane: its progress and each new thing it says go to the step, its job id is
 * the step's, and `use` takes what it wants from the job's `out` folder before the folder is removed. A tool that answers
 * `ok: false` fails the step with its own words.
 */
export async function engineStep<T>(context: StageContext, call: EngineCall, use: (outcome: EngineOutcome) => Promise<T>, note?: (value: T) => string): Promise<T> {
  return await inStep(context, call.label, 'engine', async (step) => {
    const jobId = `${context.run.id}.${uuidv7()}`
    step.job(jobId)
    step.progress(null, 'Waiting for its card')
    try {
      return await withEngine({
        jobId, workspaceId: context.workspaceId, engine: call.engine, tool: call.tool, card: call.card, label: call.label,
        args: call.args, inputs: call.inputs, signal: context.signal,
        onProgress: (value) => step.progress(fraction(value.value, value.max), value.stage),
        onLog: (line) => step.log(line),
        onPreview: previewer(context, step, call.label),
      }, async (outcome) => {
        const said = outcome.result as { ok?: boolean; error?: string }
        if (said.ok === false) throw new Error(said.error || `The ${call.engine} engine refused the work.`)
        return await use(outcome)
      }, async (out) => {
        for (const line of await logTail(out)) step.log(line)
      })
    } catch (error) {
      if (context.signal.aborted || (error as { name?: string })?.name === 'AbortError') throw error
      // the run's error is the engine's last meaningful line; whatever else it said (a banner, a traceback) stays in the step's log
      const failure = engineFailure(call.engine, error instanceof Error ? error.message : String(error))
      for (const line of failure.log.split('\n').filter((item) => item.trim()).slice(-40)) step.log(line)
      throw new Error(failure.message)
    }
  }, note)
}

/** A file the engine wrote into its `out` folder. */
export async function outFile(outcome: EngineOutcome, name: string): Promise<Uint8Array> {
  try {
    return new Uint8Array(await readFile(join(outcome.out, name)))
  } catch {
    throw new Error(`The engine finished without its ${name}.`)
  }
}

/** Whether the engine wrote this file. */
export const hasOutFile = (outcome: EngineOutcome, name: string) => stat(join(outcome.out, name)).then((info) => info.isFile(), () => false)

/**
 * One picture as one step on the `comfyui` lane: planned, its engine's files fetched, run through the shared image runner with its
 * progress and sampler previews on the step. Resolves with the PNG and the recipe it ran.
 */
export async function pictureStep(context: StageContext, label: string, job: PictureJob, ownerId: string): Promise<{ png: Uint8Array; result: PictureResult }> {
  return await inStep(context, label, 'comfyui', async (step) => {
    const policies = await readPolicies()
    let png: Uint8Array | null = null
    let said = ''
    const result = await pictures.run(job, {
      ownerId, workspaceId: context.workspaceId, policies, signal: context.signal,
      progress: (stage, progress) => {
        if (stage && stage !== said) { said = stage; step.log(stage) }
        step.progress(progress ? fraction(progress.value, progress.max) : null, stage)
      },
      preview: previewer(context, step, label),
      save: async (bytes) => { png = bytes },
    })
    if (!png) throw new Error(`${label}: the picture did not come back.`)
    return { png: png as Uint8Array, result }
  })
}
