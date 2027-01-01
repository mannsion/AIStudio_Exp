import { createWriteStream } from 'node:fs'
import { chmod, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import type { EngineJobPayload } from '../../../../../infrastructure/conductor/contracts/jobs'
import { cancelComfyJob, conductorJson, followComfyJob, type ComfyJobRecord, type PreviewFrame } from '~/server/comfy/client'
import { findRepositoryPath } from '~/server/workspace-root'

/**
 * One-shot engine containers on Conductor's `engine` lane (infrastructure/engines): a folder under infrastructure/engines/data/jobs
 * with `in` written for the container and `out` read back, the job followed to its end. Conductor gives it a whole card (or the
 * CPU) and removes the container when it exits. The engine says how it is doing on stdout (`@@{json}` lines); Conductor turns that
 * into the job's progress, and each new thing it says it is doing is handed to `onLog` as a line, so a step can show it.
 * Cancelling the signal cancels the job; nothing here times out: a long job runs as long as it runs.
 */
export type EngineInput = { name: string } & ({ bytes: Uint8Array } | { stream: ReadableStream<Uint8Array> })

export type EngineRun = {
  jobId: string
  workspaceId: string
  parentId?: string | null
  engine: string
  tool: string
  card: EngineJobPayload['card']
  /** Progress text before the tool's first line ("Building the shape"). */
  label?: string
  live?: { port: number; route: string }
  args: unknown
  inputs: readonly EngineInput[]
  signal: AbortSignal
  onProgress?: (progress: { stage: string; value: number; max: number }) => void
  /** Each new stage the engine reports, as one line (in order, never repeated back to back). */
  onLog?: (line: string) => void
  onPreview?: (frame: PreviewFrame) => void
}

export type EngineOutcome = { out: string; result: Record<string, unknown>; card: string | null }

/** A failed job keeps its input and output directory for inspection or a trusted resume. */
export class RetainedEngineJobError extends Error {
  constructor(readonly jobId: string, readonly folder: string, readonly path: string, readonly cancelled: boolean, cause: unknown) {
    const detail = cause instanceof Error ? cause.message : String(cause)
    super(`${detail || (cancelled ? 'Cancelled' : 'Engine job failed')}. Retained job ${jobId} at ${path}.`, { cause })
    this.name = cancelled ? 'AbortError' : 'RetainedEngineJobError'
  }
}

export type EngineDependencies = {
  root: () => string
  submit: typeof conductorJson
  follow: typeof followComfyJob
  cancel: typeof cancelComfyJob
}

function jobsRoot(): string {
  if (process.env.AISTUDIO_ENGINE_JOBS) return process.env.AISTUDIO_ENGINE_JOBS
  const engines = findRepositoryPath('infrastructure/engines', process.cwd())
  if (!engines) throw new Error('Cannot find infrastructure/engines. Run AIStudio from its repository or set AISTUDIO_ENGINE_JOBS.')
  return join(engines, 'data', 'jobs')
}

export const engineFolderOf = (jobId: string) => jobId.replace(/[^A-Za-z0-9_-]/g, '-').slice(0, 120)

async function writeInput(path: string, input: EngineInput) {
  await mkdir(dirname(path), { recursive: true, mode: 0o777 })
  if ('bytes' in input) await writeFile(path, input.bytes)
  else await pipeline(Readable.fromWeb(input.stream as never), createWriteStream(path))
}

/**
 * Runs one engine tool to its end and gives its `out` folder to `use`, which takes what it wants from it. `always` runs whether it
 * worked or not (keeping the log). The job's folder is removed only after successful collection.
 */
export async function withEngine<T>(run: EngineRun, use: (outcome: EngineOutcome) => Promise<T>, always?: (out: string) => Promise<void>, dependencies: Partial<EngineDependencies> = {}): Promise<T> {
  const deps = { root: jobsRoot, submit: conductorJson, follow: followComfyJob, cancel: cancelComfyJob, ...dependencies }
  const folder = engineFolderOf(run.jobId)
  const root = deps.root()
  const home = join(root, folder)
  const input = join(home, 'in')
  const out = join(home, 'out')
  const cancel = () => { void deps.cancel(run.jobId, run.workspaceId).catch(() => {}) }
  let collected = false
  let said = ''
  const progress = (value: { stage: string; value: number; max: number }) => {
    if (value.stage && value.stage !== said) { said = value.stage; run.onLog?.(value.stage) }
    run.onProgress?.({ stage: value.stage, value: value.value, max: value.max })
  }
  try {
    await mkdir(input, { recursive: true, mode: 0o777 })
    await mkdir(out, { recursive: true, mode: 0o777 })
    await chmod(home, 0o777)
    await chmod(input, 0o777)
    await chmod(out, 0o777)
    // What this engine keeps between jobs on this card.
    const cache = join(root, '..', 'cache', `${run.engine}-${run.card}`)
    await mkdir(cache, { recursive: true, mode: 0o777 })
    await chmod(cache, 0o777)
    for (const file of run.inputs) await writeInput(join(input, file.name), file)
    await writeFile(join(input, 'args.json'), JSON.stringify(run.args ?? {}))
    run.signal.throwIfAborted()
    const payload: EngineJobPayload = { kind: 'engine', engine: run.engine, tool: run.tool, folder, card: run.card, ...run.label ? { label: run.label } : {}, ...run.live ? { live: run.live } : {} }
    await deps.submit<ComfyJobRecord>('/jobs', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ id: run.jobId, workspaceId: run.workspaceId, parentId: run.parentId ?? null, lane: 'engine', payload }),
    })
    run.signal.addEventListener('abort', cancel, { once: true })
    if (run.signal.aborted) cancel()
    const record = await deps.follow(run.jobId, run.workspaceId, run.signal, progress, run.onPreview)
    if (record.state === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
    if (record.state === 'failed') throw new Error(record.error?.trim() || `The ${run.engine} engine failed without saying why.`)
    const result = await readFile(join(out, 'result.json'), 'utf8').then((text) => JSON.parse(text) as Record<string, unknown>).catch(() => ({}))
    if (record.state !== 'done') throw new Error(`The engine job ended in state ${record.state}.`)
    const value = await use({ out, result, card: (record as ComfyJobRecord & { card?: string }).card ?? null })
    run.signal.throwIfAborted()
    collected = true
    return value
  } catch (error) {
    const cancelled = run.signal.aborted || (error instanceof DOMException && error.name === 'AbortError')
    throw new RetainedEngineJobError(run.jobId, folder, home, cancelled, error)
  } finally {
    run.signal.removeEventListener('abort', cancel)
    await always?.(out).catch(() => {})
    if (collected && !run.signal.aborted) await rm(home, { recursive: true, force: true }).catch(() => {})
  }
}

/** A file's media type by its name, for writing an engine's outputs into a store. */
export const engineFileType = (name: string) => /\.png$/i.test(name) ? 'image/png' : /\.jpe?g$/i.test(name) ? 'image/jpeg' : /\.glb$/i.test(name) ? 'model/gltf-binary' : /\.json$/i.test(name) ? 'application/json' : /\.wav$/i.test(name) ? 'audio/wav' : /\.mp4$/i.test(name) ? 'video/mp4' : /\.txt$/i.test(name) ? 'text/plain' : 'application/octet-stream'
