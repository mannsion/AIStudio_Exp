import type { JsonObject } from '~/lib/json'
import { runAnatomy } from '~/server/anatomy/client'
import { ensureServiceRunning } from '~/server/services/ensure'
import type { StageContext, StageResult, StepHandle } from '../../contracts/runner'
import type { Gate, Json, LayerId, Metric, StageId } from '../../contracts/types'
import { runFileOf } from '../../domain/files'
import { workerFailure } from '../../domain/errors'
import { decodePart, meshGlb } from '../../domain/live-part'
import { parseMetrics } from '../../domain/metrics'
import { opParams } from '../../domain/params'

/**
 * A grow stage (infrastructure/anatomy/docs/grow.md): its inputs read from the upstream runs by role, its op run on the anatomy
 * worker (Conductor's `anatomy` lane, `gpu: false`: CPU work that never waits for a card), the op's step, log and live mesh parts
 * fed into the run's step as it works, and every output kept in the run's folder with its role, kind and layer. Each `*.metrics.json`
 * becomes the run's measurements and checks; a missed check is shown and never fails the run.
 */

/** An input read from an upstream run by role; `unless` skips it when an input of that name was already found (a fallback). */
export type GrowInput = { name: string; stage: StageId; role: string; optional?: boolean; unless?: string }
export type GrowSpec = {
  op: string
  /** The step's words while the op runs ("Measuring the sculpt and placing the skeleton"). */
  label: string
  inputs: readonly GrowInput[]
  /** Files the stage made itself (a brought-in sculpt). */
  extra?: readonly { name: string; bytes: Uint8Array }[]
  /** Extra inputs found at run time, each in its own visible step (the views paint reads, the views' points). */
  more?: (context: StageContext) => Promise<{ name: string; bytes: Uint8Array }[]>
  params: Record<string, Json>
}

/** The viewer layer a live part of the op's feed belongs to. */
const LIVE_LAYERS: Record<string, LayerId> = { shell: 'mold', bone: 'bones', ligament: 'muscles', muscle: 'muscles', fascia: 'muscles', fat: 'fat', skin: 'skin', flesh: 'muscles' }

type WatchLine = { at: number; text: string }

/** Follows the op's watch state into the step: its current step and progress, new log lines, and its newest live mesh part. */
export function watchInto(context: StageContext, step: StepHandle) {
  let lastLine: WatchLine | null = null
  let parts = 0
  return async (data: JsonObject, job: { file(name: string): Promise<Uint8Array | null> }) => {
    const current = data.step as { label?: unknown; done?: unknown; total?: unknown } | null | undefined
    if (current && typeof current.label === 'string') {
      const done = Number(current.done), total = Number(current.total)
      step.progress(Number.isFinite(done) && Number.isFinite(total) && total > 0 ? done / total : null, current.label)
    }
    const log = Array.isArray(data.log) ? data.log as unknown as WatchLine[] : []
    let from = 0
    if (lastLine) {
      const seen = log.findLastIndex((line) => line.at === lastLine!.at && line.text === lastLine!.text)
      from = seen + 1
    }
    for (const line of log.slice(from)) if (line && typeof line.text === 'string') step.log(line.text)
    if (log.length) lastLine = log[log.length - 1]
    const live = data.live as { parts?: unknown } | undefined
    const count = Number(live?.parts)
    if (Number.isInteger(count) && count > parts) {
      parts = count
      const seq = count - 1
      const bytes = await job.file(`live/${String(seq).padStart(5, '0')}.part`)
      if (!bytes) return
      const part = decodePart(bytes)
      // a chunk of a surface still being extracted is a piece, not something to show on its own
      if (part.name.includes(':chunk:') || !part.indices.length) return
      const path = `part-${seq}.glb`
      await context.writeLive(path, meshGlb(part.name, part.positions, part.indices))
      step.preview({ path: `live/${path}`, kind: 'mesh', label: part.name, layer: LIVE_LAYERS[part.layer] ?? null })
    }
  }
}

/** What the stages call to run an op and to make sure the worker is up; the tests put fakes here (no worker, no Conductor). */
export const anatomyBackend = { run: runAnatomy, ensure: ensureServiceRunning }

/** What a grow op gave: its numbers and checks, and every file it wrote by name (the head ring reads the bust and the grafted sculpt back). */
export type GrowResult = StageResult & { files: ReadonlyMap<string, Uint8Array> }

export async function runGrow(context: StageContext, spec: GrowSpec): Promise<GrowResult> {
  const { signal } = context
  const gather = context.step('Gathering the inputs', 'app')
  const inputs: { name: string; bytes: Uint8Array }[] = [...spec.extra ?? []]
  for (const input of spec.inputs) {
    if (input.unless && inputs.some((item) => item.name === input.unless)) continue
    let upstream: ReturnType<StageContext['upstream']>
    let path: string
    try {
      upstream = context.upstream(input.stage)
      path = upstream.file(input.role).path
    } catch (error) {
      if (input.optional) { gather.log(`No ${input.name}: ${error instanceof Error ? error.message : String(error)}`); continue }
      throw error
    }
    inputs.push({ name: input.name, bytes: await upstream.read(path) })
    gather.log(`${input.name} from the picked ${input.stage} run`)
  }
  gather.done(`${inputs.length} file${inputs.length === 1 ? '' : 's'}`)
  if (spec.more) inputs.push(...await spec.more(context))

  const starting = context.step('Starting the anatomy worker', 'app')
  await anatomyBackend.ensure('anatomy', { signal, onStarting: () => starting.progress(null, 'The anatomy worker is starting') })
  starting.done()

  const work = context.step(spec.label, 'anatomy')
  let files: Map<string, Uint8Array>
  try {
    ({ files } = await anatomyBackend.run({
      op: spec.op, params: spec.params as JsonObject, inputs, workspaceId: context.workspaceId, gpu: false, signal,
      onSubmitted: (jobId) => work.job(jobId),
      onProgress: (progress) => work.progress(progress.max > 0 ? progress.value / progress.max : null, progress.stage),
      onWatch: watchInto(context, work),
    }))
  } catch (error) {
    if (signal.aborted || (error as { name?: string })?.name === 'AbortError') throw error
    // a bare exception is not an explanation: the user reads that the op stopped, the worker's own text stays in the log
    const failure = workerFailure(spec.op, error instanceof Error ? error.message : String(error))
    if (failure.log) for (const line of failure.log.split('\n').slice(-40)) work.log(line)
    throw new Error(failure.message)
  }
  work.done()

  const save = context.step('Keeping the results', 'app')
  const metrics: Metric[] = [], gates: Gate[] = []
  const names = [...files.keys()].sort()
  for (const [index, name] of names.entries()) {
    signal.throwIfAborted()
    const bytes = files.get(name)!
    const file = runFileOf(name)
    if (!file.path.includes('/')) await context.write(file, bytes)
    if (file.role === 'metrics') {
      let parsed
      try {
        parsed = parseMetrics(JSON.parse(new TextDecoder().decode(bytes)), name)
      } catch {
        throw new Error(`The op's ${name} is not JSON.`)
      }
      metrics.push(...parsed.metrics)
      gates.push(...parsed.gates)
      for (const problem of parsed.problems) save.log(problem)
    }
    save.progress((index + 1) / names.length, name)
  }
  save.done(`${names.length} file${names.length === 1 ? '' : 's'}`)
  return { metrics, gates, files }
}

/** A grow stage's params as its op reads them. */
export const growParams = (context: StageContext) => opParams(context.run.stage, context.params)

/** The mold of a sculpt (`grow_mold`): cleaned, put in the character frame and scaled to the brief's height. For the sculpt stage and a brought-in sculpt. */
export function runMold(context: StageContext, sculpt: Uint8Array): Promise<StageResult> {
  return runGrow(context, {
    op: 'grow_mold', label: 'Cleaning the sculpt and putting it in the character frame', inputs: [],
    extra: [{ name: 'sculpt.glb', bytes: sculpt }], params: { height_m: context.character.brief.heightCm / 100 },
  })
}
