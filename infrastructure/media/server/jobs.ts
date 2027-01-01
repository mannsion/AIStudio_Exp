import { readdir, rm, stat, writeFile } from 'node:fs/promises'
import type { MediaJobRequest, MediaJobStatus, MediaProbe } from '../contracts/api.ts'
import { buildPlan, specInputs, validateSpec } from '../lib/ffmpeg/args.ts'
import { SpecError, validateName } from '../lib/ffmpeg/names.ts'
import { probeFile } from '../lib/ffmpeg/probe.ts'
import { startFfmpeg } from '../lib/ffmpeg/run.ts'
import { parseAnalysis } from '../lib/ffmpeg/sound.ts'
import { lipsyncPlan, parseRhubarb, rhubarbFailure } from '../lib/rhubarb/lipsync.ts'
import { startRhubarb } from '../lib/rhubarb/run.ts'
import { mimeFor } from './mime.ts'

type Job = {
  request: MediaJobRequest
  status: MediaJobStatus
  handle: { cancel: () => void; done: Promise<unknown> } | null
  cancelRequested: boolean
  listeners: Set<(status: MediaJobStatus) => void>
  expiry: ReturnType<typeof setTimeout> | undefined
}

export type JobManagerOptions = {
  scratchDir: string
  ffmpeg: string[]
  ffprobe: string[]
  /** The `rhubarb` command for `lipsync` (default `rhubarb` on PATH). */
  rhubarb?: string[]
  parallel: number
  fontFile?: string | null
  retentionMs?: number
  graceMs?: number
}

const TERMINAL = new Set(['done', 'failed', 'cancelled'])

export class JobManager {
  #jobs = new Map<string, Job>()
  #queue: Job[] = []
  #running = 0

  constructor(private readonly options: JobManagerOptions) {}

  dir(id: string): string {
    return `${this.options.scratchDir}/${validateName(id, 'job id')}`
  }

  /** Idempotent by id: a repeated POST returns the existing job. Throws SpecError for a bad spec. */
  submit(request: MediaJobRequest): MediaJobStatus {
    const id = validateName(request?.id, 'job id')
    const existing = this.#jobs.get(id)
    if (existing) return structuredClone(existing.status)
    validateSpec(request.spec)
    const job: Job = {
      request,
      status: { id, state: 'queued', op: request.spec.op, progress: null, outputs: [], startedAt: null, finishedAt: null },
      handle: null,
      cancelRequested: false,
      listeners: new Set(),
      expiry: undefined,
    }
    this.#jobs.set(id, job)
    this.#queue.push(job)
    queueMicrotask(() => this.#pump())
    return structuredClone(job.status)
  }

  get(id: string): MediaJobStatus | null {
    const job = this.#jobs.get(id)
    return job ? structuredClone(job.status) : null
  }

  cancel(id: string): MediaJobStatus | null {
    const job = this.#jobs.get(id)
    if (!job) return null
    if (TERMINAL.has(job.status.state)) return structuredClone(job.status)
    job.cancelRequested = true
    if (job.status.state === 'queued') {
      this.#queue = this.#queue.filter((queued) => queued !== job)
      this.#finish(job, 'cancelled')
    } else job.handle?.cancel()
    return structuredClone(job.status)
  }

  /** Calls `listener` on every change; returns an unsubscribe. */
  subscribe(id: string, listener: (status: MediaJobStatus) => void): (() => void) | null {
    const job = this.#jobs.get(id)
    if (!job) return null
    job.listeners.add(listener)
    return () => job.listeners.delete(listener)
  }

  /** Drops the job's status (after cancelling a running one) and removes its scratch files. */
  async deleteFiles(id: string): Promise<number> {
    validateName(id, 'job id')
    const job = this.#jobs.get(id)
    if (job && !TERMINAL.has(job.status.state)) {
      this.cancel(id)
      await job.handle?.done.catch(() => {})
    }
    this.#forget(id)
    let deleted = 0
    try {
      const entries = await readdir(this.dir(id))
      deleted = entries.length
      await rm(this.dir(id), { recursive: true, force: true })
    } catch (error) {
      if ((error as NodeJS.ErrnoException)?.code !== 'ENOENT') throw error
    }
    return deleted
  }

  #forget(id: string) {
    const job = this.#jobs.get(id)
    if (!job) return
    clearTimeout(job.expiry)
    this.#queue = this.#queue.filter((queued) => queued !== job)
    this.#jobs.delete(id)
  }

  #emit(job: Job) {
    for (const listener of job.listeners) listener(structuredClone(job.status))
  }

  #finish(job: Job, state: 'done' | 'failed' | 'cancelled', error?: string) {
    job.status.state = state
    job.status.finishedAt = Date.now()
    if (error) job.status.error = error
    job.handle = null
    this.#emit(job)
    job.expiry = setTimeout(() => this.#forget(job.status.id), this.options.retentionMs ?? 24 * 60 * 60 * 1000)
    job.expiry.unref?.()
  }

  #pump() {
    while (this.#running < this.options.parallel && this.#queue.length) {
      const job = this.#queue.shift()!
      this.#running++
      this.#run(job).catch((error) => this.#finish(job, 'failed', error instanceof Error ? error.message : String(error))).finally(() => {
        this.#running--
        this.#pump()
      })
    }
  }

  async #run(job: Job) {
    const { spec } = job.request
    const dir = this.dir(job.status.id)
    job.status.state = 'running'
    job.status.startedAt = Date.now()
    this.#emit(job)

    const inputs = specInputs(spec)
    for (const name of inputs) {
      try {
        await stat(`${dir}/${name}`)
      } catch {
        return this.#finish(job, 'failed', `Input "${name}" is not in the job's scratch files.`)
      }
    }
    if (spec.op === 'lipsync') return await this.#lipsync(job, spec, dir)
    if (spec.op === 'probe') {
      job.status.probe = await probeFile(this.options.ffprobe, `${dir}/${spec.input}`)
      return this.#finish(job, job.cancelRequested ? 'cancelled' : 'done')
    }
    const needsProbe = ['assemble', 'transcode', 'normalize', 'analyze', 'waveform', 'audio'].includes(spec.op) || (spec.op === 'frames' && !Array.isArray(spec.at))
    const probes: MediaProbe[] = []
    if (needsProbe) {
      for (const name of inputs) probes.push(await probeFile(this.options.ffprobe, `${dir}/${name}`))
    }
    if (job.cancelRequested) return this.#finish(job, 'cancelled')

    // sheet labels and titles need a font file; without one labels are skipped and titles are refused
    let fontFile: string | undefined
    if (((spec.op === 'frames' && spec.sheet?.label) || (spec.op === 'assemble' && spec.titles?.length)) && this.options.fontFile) {
      try {
        await stat(this.options.fontFile)
        fontFile = this.options.fontFile
      } catch { /* no font: labels are skipped */ }
    }
    let plan
    try {
      plan = buildPlan(spec, { dir, probes, fontFile })
    } catch (error) {
      if (error instanceof SpecError) return this.#finish(job, 'failed', error.message)
      throw error
    }

    const handle = startFfmpeg(this.options.ffmpeg, plan.args, {
      totalFrames: plan.totalFrames,
      graceMs: this.options.graceMs,
      collectStderr: spec.op === 'analyze',
      onProgress: (progress) => {
        job.status.progress = progress
        this.#emit(job)
      },
    })
    job.handle = handle
    if (job.cancelRequested) handle.cancel()
    const result = await handle.done

    let outputs = plan.outputs
    if (plan.collect) outputs = await this.#collect(dir, plan.collect.prefix, plan.collect.ext)
    if (job.cancelRequested || result.code !== 0) {
      await this.#removePartial(dir, outputs)
      return job.cancelRequested
        ? this.#finish(job, 'cancelled')
        : this.#finish(job, 'failed', `ffmpeg exited with code ${result.code}\n${result.stderrTail}`.trim())
    }
    // `analyze` writes no file: its findings are in what the filters logged
    if (spec.op === 'analyze') {
      job.status.analysis = parseAnalysis(result.stderr ?? '', probes[0]?.durationMs ?? 0)
      return this.#finish(job, 'done')
    }
    const files: MediaJobStatus['outputs'] = []
    for (const name of outputs) {
      try {
        const info = await stat(`${dir}/${name}`)
        files.push({ name, size: info.size, mime: mimeFor(name) })
      } catch {
        return this.#finish(job, 'failed', `ffmpeg finished but wrote no "${name}".\n${result.stderrTail}`.trim())
      }
    }
    if (!files.length) return this.#finish(job, 'failed', `ffmpeg wrote no output.\n${result.stderrTail}`.trim())
    job.status.outputs = files
    this.#finish(job, 'done')
  }

  /** Rhubarb over the WAV with the dialog beside it; its JSON becomes the status's `lipsync` and the output file. */
  async #lipsync(job: Job, spec: Extract<MediaJobRequest['spec'], { op: 'lipsync' }>, dir: string) {
    let plan
    try {
      plan = lipsyncPlan(spec, dir)
    } catch (error) {
      if (error instanceof SpecError) return this.#finish(job, 'failed', error.message)
      throw error
    }
    if (plan.dialog) await writeFile(`${dir}/${plan.dialog.name}`, plan.dialog.text, 'utf8')
    if (job.cancelRequested) return this.#finish(job, 'cancelled')
    const handle = startRhubarb(this.options.rhubarb ?? ['rhubarb'], plan.args, { graceMs: this.options.graceMs })
    job.handle = handle
    if (job.cancelRequested) handle.cancel()
    const result = await handle.done
    if (job.cancelRequested) return this.#finish(job, 'cancelled')
    if (result.code !== 0) return this.#finish(job, 'failed', `rhubarb exited with code ${result.code}: ${rhubarbFailure(result.stderr) ?? result.stderr}`.trim())
    let lipsync
    try {
      lipsync = parseRhubarb(result.stdout)
    } catch (error) {
      return this.#finish(job, 'failed', `${error instanceof Error ? error.message : String(error)}\n${result.stderr}`.trim())
    }
    const bytes = new TextEncoder().encode(JSON.stringify(lipsync))
    await writeFile(`${dir}/${plan.output}`, bytes)
    job.status.lipsync = lipsync
    job.status.outputs = [{ name: plan.output, size: bytes.length, mime: mimeFor(plan.output) }]
    this.#finish(job, 'done')
  }

  async #collect(dir: string, prefix: string, ext: string): Promise<string[]> {
    const pattern = new RegExp(`^${prefix.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}-(\\d+)\\.${ext}$`)
    const found: { name: string; n: number }[] = []
    for (const name of await readdir(dir)) {
      const match = pattern.exec(name)
      if (match) found.push({ name, n: Number(match[1]) })
    }
    return found.sort((a, b) => a.n - b.n).map((file) => file.name)
  }

  async #removePartial(dir: string, outputs: string[]) {
    for (const name of outputs) await rm(`${dir}/${name}`, { force: true }).catch(() => {})
  }
}
