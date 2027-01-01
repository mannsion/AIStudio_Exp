import { uuidv7 } from '~/lib/ids'
import { H3_FPS } from '~/lib/video/h3'
import type { ImageJob } from '~/lib/image-runs/types'
import type { EventPayloads } from '~/lib/events/contract'
import type { JournalEntry } from '~/lib/journal/types'
import type { JsonObject } from '~/lib/json'
import type { AppPolicies } from '~/lib/policies/schema'
import { currentAgentTurn, runInTurn } from '~/server/agents/turn-context'
import { runWorkflow, type RunWorkflowInput } from '~/server/comfy/run'
import type { PreviewFrame } from '~/server/comfy/client'
import { publish } from '~/server/events/bus'
import type { SupportProgress } from '~/server/image-runs/support'
import { isCompletePng } from '~/server/image-runs/png'
import { plainArgs } from '~/server/journal'
import { media, type MediaInput } from '~/server/media/client'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import { videoEngine } from '~/server/video/engine'
import { H3_ENGINE, levelSound } from '~/server/video/h3'
import { activeWorkspace } from '~/server/workspaces/session'
import type { MediaJobSpec, MediaProbe } from '../../../../../../../infrastructure/media/contracts/api'
import { FACE_REFINE_STAGES, type TakeRun } from '~/server/video/finish-runs'
import type { Actor, FinishOp, ScriptsItem } from '../contracts/types'
import type { ScriptsStore } from './store'

/**
 * The finishing runs of Video › Scripts' takes (48 or 60 fps, a 2× upscale, the sound and the faces redone): 48 or 60 fps by RIFE, a 2× FlashVSR upscale, the sound
 * redone (ComfyUI-H3-AudioRefine) and the faces redone (ComfyUI-H3-FaceRefine). Each makes a new take item beside the one it came from,
 * which is never changed; the run is tracked like a take (an `image.run` owned by the new item, with progress and a stop), waits its turn
 * on the workspace's one-take-at-a-time video line (the same line the takes of `jobs.ts` use) and gets its poster and last frame from
 * the media service. The run builders are the H3 refine workflows and stages, written here over a Scripts take's facts and recipe.
 */

export type ScriptsFinisher = {
  /**
   * Queues one finishing run of a ready take: a new take item (the same shot, `finish { from, op }`, the source's key and basis) is created
   * at once and returned; the run fills it. Refuses, in one sentence, a take that cannot be finished that way.
   */
  finish(store: ScriptsStore, sessionId: string, takeId: string, op: FinishOp, actor: Actor): Promise<ScriptsItem>
  list(): ImageJob[]
  running(itemId: string): boolean
  cancel(itemId: string): Promise<void>
}

export type ScriptsFinishDeps = {
  policies: () => Promise<AppPolicies>
  workspaceId: () => string
  announce: (workspaceId: string, job: ImageJob) => void
  /** Publishes a live preview frame of a run (`run.preview`) beside its `image.run`. */
  announcePreview?: (workspaceId: string, preview: EventPayloads['run.preview']) => void
  now: () => number
  /** How long a finished run stays in the live list. */
  keepMs: number
  /** One ComfyUI workflow to a video (default: the shared workflow runner). */
  run: (input: RunWorkflowInput) => Promise<{ bytes: Uint8Array; mime: string }>
  media: Pick<typeof media, 'run' | 'download' | 'cleanup'>
  /** Brings a clip's sound to H3's loudness (default: `levelSound`). */
  level: (clip: Uint8Array, options: { workspaceId: string; jobId: string; signal: AbortSignal }) => Promise<Uint8Array>
  lane: () => Promise<{ lane: 'comfyui-video'; service: 'comfyui' | 'comfyui-video' }>
  /** Waits for the given stages of `models/comfyui.json` to be in Weightroom, downloading what is missing. */
  support: (stages: readonly string[], signal: AbortSignal, report: (progress: SupportProgress) => void) => Promise<void>
}

type Handle = { signal: AbortSignal; progress: (stage: string, progress?: ImageJob['progress']) => void; preview: (frame: PreviewFrame) => void }
type Tracked = { job: ImageJob; controller: AbortController; workspaceId: string; finished: Promise<void> }
type Outcome = { status: 'failed' | 'cancelled'; error: string | null }
type Ctx = { store: ScriptsStore; workspaceId: string; actor: Actor; policies: Promise<AppPolicies> }
/** The shape of a place in the line `jobs.ts` keeps: the same map is shared, so a finishing run waits behind takes and the other way round. */
type Ticket = { running: boolean; start: (() => void) | null }

const ANNOUNCE_MS = 250
const END_SIDE = 'end.png'
/** The stage of the label, the words of the journal and the sentence of a refusal, by operation. */
const LABELS: Record<FinishOp, string> = { fps48: '48 fps', fps60: '60 fps', upscale: '2× upscale', sound: 'sound fixed', faces: 'faces refined' }
/** FlashVSR's seed input stops at 2^50. */
const FLASHVSR_SEED_MAX = 2 ** 50
/** H3 makes its clips on a 17k+5 frame grid; the sound and face passes need it. */
const H3_STEP = 17
const MIN_FRAMES = 5

const aborted = (error: unknown, signal: AbortSignal) => signal.aborted || (error instanceof DOMException && error.name === 'AbortError')
const plainJson = (value: unknown): JsonObject => JSON.parse(JSON.stringify(value)) as JsonObject
const bytesOf = async (stream: ReadableStream<Uint8Array>) => new Uint8Array(await new Response(stream).arrayBuffer())
/** A media step's id: the media service takes letters, digits, "_", "-" and "." only. */
const stepId = (jobId: string, step: string) => `${jobId.replace(/[^A-Za-z0-9_.-]+/g, '-')}-${step}`
const isH3Grid = (frames: number) => Number.isInteger(frames) && frames >= MIN_FRAMES && (frames - MIN_FRAMES) % H3_STEP === 0

/** The models, LoRAs and shifts a take was made with, as a ComfyUI run must keep them (a Scripts take's recipe names the models by role). */
function madeWith(recipe: JsonObject | null): Record<string, string | number | { name: string; strength: number }[]> {
  const params: Record<string, string | number | { name: string; strength: number }[]> = {}
  const compiled = recipe?.compiled && typeof recipe.compiled === 'object' && !Array.isArray(recipe.compiled) ? (recipe.compiled as Record<string, unknown>).params : null
  if (compiled && typeof compiled === 'object') {
    const made = compiled as Record<string, unknown>
    if (typeof made.shift_video === 'number') params.shift_video = made.shift_video
    if (typeof made.shift_audio === 'number') params.shift_audio = made.shift_audio
    if (typeof made.attention === 'string') params.attention = made.attention
  }
  const models = Array.isArray(recipe?.models) ? recipe.models as { role?: unknown; name?: unknown }[] : []
  const keys: Record<string, string> = { model: 'model', 'text-encoder': 'text_encoder', vae: 'vae', 'audio-vae': 'audio_vae' }
  for (const model of models) {
    const key = typeof model.role === 'string' ? keys[model.role] : undefined
    if (key && typeof model.name === 'string' && model.name) params[key] = model.name
  }
  const loras = Array.isArray(recipe?.loras) ? recipe.loras as { name?: unknown; strength?: unknown }[] : []
  params.loras = loras.flatMap((lora) => typeof lora.name === 'string' && typeof lora.strength === 'number' ? [{ name: lora.name, strength: lora.strength }] : [])
  return params
}

/** The ComfyUI run of one finishing operation over a ready take, or the sentence saying why it cannot be done. */
export function finishRunOf(take: ScriptsItem, op: FinishOp, seed: number): TakeRun {
  const facts = take.media
  if (!facts || facts.type !== 'video' || !facts.width || !facts.height || !facts.frames || !facts.fps) throw new Error(`"${take.label}" has no video to finish.`)
  const { width, height, frames, fps } = facts
  if (op === 'fps48' || op === 'fps60') {
    if (fps !== H3_FPS) throw new Error(`"${take.label}" runs at ${fps} fps: only a ${H3_FPS} fps take is interpolated.`)
    const target = op === 'fps48' ? 48 : 60
    return {
      workflow: 'minimax-h3-interpolate',
      params: { multiplier: op === 'fps48' ? 2 : 5, seed },
      stages: ['frame-interpolation-rife'],
      ...op === 'fps60' ? { retime: true } : {},
      output: { width, height, frames: op === 'fps48' ? frames * 2 : Math.floor((frames * 5) / 2), fps: target },
    }
  }
  if (op === 'upscale') {
    return {
      workflow: 'minimax-h3-video-upscale',
      params: { scale: 2, seed: seed % FLASHVSR_SEED_MAX },
      stages: ['video-upscale-flashvsr'],
      output: { width: width * 2, height: height * 2, frames, fps },
    }
  }
  const prompt = typeof take.recipe?.prompt === 'string' ? take.recipe.prompt : ''
  if (!prompt) throw new Error(`"${take.label}" has no recorded prompt: render the shot again to work on its ${op === 'sound' ? 'sound' : 'faces'}.`)
  if (!isH3Grid(frames)) throw new Error(`"${take.label}" has ${frames} frames, not H3's 17k+5 grid (a finishing copy leaves it): work on the take it was made from.`)
  const output = { width, height, frames, fps }
  if (op === 'sound') {
    return {
      workflow: 'minimax-h3-audio-refine',
      params: { prompt, width, height, length: frames, fps, steps: 12, audio_denoise: 0.5, video_denoise: 0, seed, ...madeWith(take.recipe) },
      output,
    }
  }
  return {
    workflow: 'minimax-h3-face-refine',
    params: { prompt, fps, steps: 8, denoise: 0.4, seed, ...madeWith(take.recipe) },
    stages: [...FACE_REFINE_STAGES],
    output,
  }
}

/** The one plain sentence for a take that cannot be finished this way, or null. */
function refusalOf(take: ScriptsItem | null, op: FinishOp, siblings: readonly ScriptsItem[]): string | null {
  if (!take) return 'This take is no longer in the pool.'
  if (take.kind !== 'take') return `"${take.label}" is not a take: finishing works on a take.`
  if (take.state !== 'ready') return `"${take.label}" is not ready: wait for it to finish first.`
  if (take.media?.type !== 'video') return `"${take.label}" has no video to finish.`
  if (take.finish?.op === op) return `"${take.label}" is already ${LABELS[op]}: finish the take it was made from, or another way.`
  const twin = siblings.find((item) => item.kind === 'take' && item.finish?.from === take.id && item.finish.op === op && item.state !== 'failed' && item.state !== 'cancelled')
  if (twin) return `"${take.label}" already has a copy made ${LABELS[op]}: "${twin.label}".`
  return null
}

/** The finishing runs of a workspace's takes; `line` is the map `jobs.ts` keeps its video line in (shared, so the two never run at once). */
export function createScriptsFinisher(
  deps: ScriptsFinishDeps,
  work: Map<string, Tracked> = new Map(),
  line: Map<string, Ticket[]> = new Map(),
): ScriptsFinisher {
  const running = (id: string) => Boolean(work.get(id)?.job.running)

  function contextOf(store: ScriptsStore, actor: Actor): Ctx {
    // workspaceId() throws when no workspace is open
    const workspaceId = deps.workspaceId()
    const policies = deps.policies()
    void policies.catch(() => {})
    return { store: store.capture(), workspaceId, actor, policies }
  }

  /** Runs `body` as a tracked job of `targetId`; `end` records a failure or a stop on the item. */
  function track(ctx: Ctx, targetId: string, label: string, body: (handle: Handle) => Promise<void>, end: (outcome: Outcome) => Promise<void>): Tracked {
    if (running(targetId)) throw new Error('This is already being made. Wait for it or stop it first.')
    const controller = new AbortController()
    const job: ImageJob = {
      id: crypto.randomUUID(), ownerId: targetId, outputId: targetId, kind: 'generate', phase: 'queued', running: true, stage: label, progress: null,
      startedAt: deps.now(), finishedAt: null, error: null, retryable: undefined,
    }
    const tracked: Tracked = { job, controller, workspaceId: ctx.workspaceId, finished: Promise.resolve() }
    let announced = 0
    let trailing: ReturnType<typeof setTimeout> | null = null
    const send = () => { trailing = null; announced = Date.now(); deps.announce(ctx.workspaceId, structuredClone(job)) }
    const announce = (now = true) => {
      if (now || Date.now() - announced >= ANNOUNCE_MS) { if (trailing) clearTimeout(trailing); send(); return }
      trailing ??= setTimeout(send, ANNOUNCE_MS - (Date.now() - announced))
    }
    const handle: Handle = {
      signal: controller.signal,
      progress(stage, progress = null) {
        const phase = /^(waiting|queued)/i.test(stage) ? 'queued' : 'running'
        const moved = job.phase !== phase || job.stage !== stage
        job.phase = phase
        job.stage = stage
        job.progress = progress && progress.max > 0 ? progress : null
        announce(moved)
      },
      preview(frame) {
        deps.announcePreview?.(ctx.workspaceId, { ownerId: targetId, jobId: job.id, at: frame.at, mime: frame.mime, data: frame.data })
      },
    }
    work.set(targetId, tracked)
    announce()
    const run = async () => {
      try {
        await body(handle)
        job.phase = 'complete'
        job.stage = 'Done'
      } catch (error) {
        const cancelled = aborted(error, controller.signal)
        const errorChars = (await ctx.policies.catch(() => null))?.validation.errorChars ?? 1000
        job.phase = cancelled ? 'cancelled' : 'error'
        job.stage = cancelled ? 'Cancelled' : 'Failed'
        job.error = cancelled ? null : ((error instanceof Error ? error.message : String(error ?? '')).trim() || 'The work failed and the engine gave no reason.').slice(0, errorChars)
        await end({ status: cancelled ? 'cancelled' : 'failed', error: job.error }).catch(() => {})
      } finally {
        job.running = false
        job.progress = null
        job.finishedAt = deps.now()
        announce()
        setTimeout(() => { if (work.get(targetId) === tracked) work.delete(targetId) }, deps.keepMs)
      }
    }
    // inside the asking agent turn, so what the work starts is that turn's child job
    const turn = ctx.actor.by === 'agent' ? ctx.actor.turn : null
    tracked.finished = turn ? runInTurn(turn, run) : run()
    return tracked
  }

  /** Appends to the session's journal; the journal never fails the work. */
  async function journal(ctx: Ctx, sessionId: string, action: string, target: string, args: Record<string, unknown>, result: string | null): Promise<void> {
    const entry: JournalEntry = {
      at: deps.now(), by: ctx.actor.by, turn: ctx.actor.by === 'agent' ? ctx.actor.turn : null, area: ctx.actor.by === 'user' ? ctx.actor.area : null,
      action, target, args: plainArgs(args), result,
    }
    await ctx.store.appendJournal(sessionId, entry).catch(() => {})
  }

  /** What a stopped or failed run leaves on its item: the engine's own words (an item that has its file stays usable). */
  const endItem = (ctx: Ctx, sessionId: string, itemId: string, op: FinishOp) => async (outcome: Outcome): Promise<void> => {
    await ctx.store.updateItem(sessionId, itemId, (item) => {
      if (item.state === 'ready') return item
      return { ...item, state: item.media ? 'ready' : outcome.status, error: outcome.status === 'failed' ? outcome.error : null }
    }).catch(() => {})
    await journal(ctx, sessionId, outcome.status === 'failed' ? 'item.failed' : 'item.cancelled', itemId, { what: 'finish', op }, outcome.error)
  }

  /** Takes a place in the workspace's video line, at once (the same line the takes use). */
  function enterLine(workspaceId: string) {
    const ticket: Ticket = { running: false, start: null }
    const tickets = line.get(workspaceId) ?? []
    tickets.push(ticket)
    line.set(workspaceId, tickets)
    const pump = () => {
      const current = line.get(workspaceId)
      if (!current || current.some((item) => item.running)) return
      const next = current[0]
      if (!next) return
      next.running = true
      next.start?.()
    }
    const leave = (): void => {
      const current = line.get(workspaceId)
      if (!current) return
      const at = current.indexOf(ticket)
      if (at >= 0) current.splice(at, 1)
      if (!current.length) line.delete(workspaceId)
      pump()
    }
    return {
      turn(signal: AbortSignal, waiting: () => void): Promise<void> {
        signal.throwIfAborted()
        return new Promise<void>((resolve, reject) => {
          const onAbort = () => { ticket.start = null; leave(); reject(signal.reason) }
          ticket.start = () => { signal.removeEventListener('abort', onAbort); resolve() }
          signal.addEventListener('abort', onAbort, { once: true })
          pump()
          if (!ticket.running) waiting()
        })
      },
      leave,
    }
  }

  /** Runs one media job on bytes and reads the named outputs; the job's scratch files are cleaned up. */
  async function mediaJob(ctx: Ctx, handle: Handle, jobId: string, spec: MediaJobSpec, inputs: MediaInput[], outputs: string[] = []): Promise<{ probe?: MediaProbe; files: Uint8Array[] }> {
    try {
      const result = await deps.media.run(spec, inputs, {
        workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal: handle.signal,
        onProgress: (value) => handle.progress(value.stage, { value: value.value, max: value.max }),
      })
      const files: Uint8Array[] = []
      for (const name of outputs.length ? outputs : result.outputs.map((item) => item.name)) files.push(await bytesOf(await deps.media.download(jobId, name)))
      return { probe: result.probe, files }
    } finally {
      await deps.media.cleanup(jobId)
    }
  }

  /** The poster and the last frame of a saved take, cut by the media service from the video. */
  async function takeSides(ctx: Ctx, sessionId: string, itemId: string, rev: number, video: Uint8Array, facts: { frames: number; fps: number; width: number; height: number }, handle: Handle): Promise<void> {
    handle.progress('Cutting the poster and the last frame')
    // half a frame before the last frame starts, in the media service's milliseconds: a seek gives the first frame at or after its time
    const last = Math.floor((Math.max(0, facts.frames - 1.5) / facts.fps) * 1000) / 1000
    const input = (): MediaInput => ({ name: 'take.mp4', bytes: video })
    const poster = await mediaJob(ctx, handle, `scripts-finish-poster-${uuidv7()}`, { op: 'thumbnail', input: 'take.mp4', at: 0, size: { width: facts.width, height: facts.height }, output: 'poster.jpg' }, [input()], ['poster.jpg'])
    const end = await mediaJob(ctx, handle, `scripts-finish-end-${uuidv7()}`, { op: 'frames', input: 'take.mp4', at: [last], output: 'end' }, [input()], [])
    const png = end.files[0]
    if (!poster.files[0]?.length) throw new Error('The media service did not return the poster.')
    if (!png || !isCompletePng(png)) throw new Error('The media service did not return the last frame.')
    await ctx.store.saveItemSide(sessionId, itemId, rev, 'poster.jpg', poster.files[0])
    await ctx.store.saveItemSide(sessionId, itemId, rev, END_SIDE, png)
  }

  /** A run's frames re-timed to its take's rate by the media service: every second frame dropped, never blended; the sound kept. */
  async function retimed(ctx: Ctx, handle: Handle, bytes: Uint8Array, output: TakeRun['output'], jobId: string): Promise<Uint8Array> {
    const spec: MediaJobSpec = {
      op: 'assemble', fps: output.fps, size: { width: output.width, height: output.height }, codec: 'h264', quality: 'final', clipAudio: 'keep', output: 'retimed.mp4',
      clips: [{ input: 'run.mp4' }],
    }
    handle.progress(`Re-timing to ${output.fps} fps`)
    const done = await mediaJob(ctx, handle, jobId, spec, [{ name: 'run.mp4', bytes }], ['retimed.mp4'])
    handle.signal.throwIfAborted()
    return done.files[0]!
  }

  /** One finishing run, on the video line: the take's file through the ComfyUI workflow, levelled, saved, with its poster and last frame. */
  async function runNow(ctx: Ctx, sessionId: string, itemId: string, sourceId: string, op: FinishOp, run: TakeRun, handle: Handle): Promise<void> {
    const { store } = ctx
    const source = await store.item(sessionId, sourceId)
    if (!source?.media) throw new Error('The take to finish is no longer in the pool, or has no file.')
    const clip = await store.readItemMedia(sessionId, source.id, source.rev)
    if (!clip) throw new Error(`"${source.label}" has no file in the workspace.`)
    await store.updateItem(sessionId, itemId, (item) => ({ ...item, state: 'running', error: null }))
    const engine = await deps.lane()
    // the files the run loads beyond the take's own (the interpolation's and the upscale's model, the face pass's detector) are in Weightroom first
    if (run.stages?.length) {
      handle.progress('Fetching models')
      await deps.support(run.stages, handle.signal, (value) => handle.progress('Fetching models', value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null))
      handle.signal.throwIfAborted()
    }
    // a fresh job id per run: Conductor answers a job id it has seen with that job
    const jobId = `scripts:finish-${op}:${itemId}:${uuidv7()}`
    handle.progress('Starting the run')
    const made = await deps.run({
      workflow: run.workflow, params: run.params, images: { clip: { bytes: clip, name: 'take.mp4' } },
      lane: engine.lane, service: engine.service, workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), output: 'video', signal: handle.signal,
      onProgress: (value) => handle.progress(value.stage, { value: value.value, max: value.max }),
      onPreview: handle.preview,
    })
    handle.signal.throwIfAborted()
    // a run whose frames come faster than its take (120 fps for 60) is re-timed to the wanted rate before it is levelled
    const timed = run.retime ? await retimed(ctx, handle, made.bytes, run.output, stepId(jobId, 'retime')) : made.bytes
    handle.progress('Levelling the sound')
    const levelled = await deps.level(timed, { workspaceId: ctx.workspaceId, jobId: stepId(jobId, 'level'), signal: handle.signal })
    handle.signal.throwIfAborted()
    handle.progress('Saving the take')
    // what the run really made: a frame interpolation can give one frame fewer than twice the take's, so the file is measured
    const probed = (await mediaJob(ctx, handle, stepId(jobId, 'probe'), { op: 'probe', input: 'take.mp4' }, [{ name: 'take.mp4', bytes: levelled }], []).catch(() => null))?.probe?.video
    const { width, height } = run.output
    const frames = probed?.frames && probed.frames > 0 ? probed.frames : run.output.frames
    const fps = probed?.fps && probed.fps > 0 ? Math.round(probed.fps) : run.output.fps
    const seconds = Math.round((frames / fps) * 100) / 100
    const facts = { type: 'video' as const, ext: 'mp4', contentType: 'video/mp4', width, height, frames, fps, seconds, hasAudio: true }
    // the record first (the item is still running), then the file, which makes it ready
    await store.updateItem(sessionId, itemId, (item) => ({
      ...item, recipe: plainJson({ ...source.recipe, kind: 'finish', op, from: source.id, workflow: run.workflow, params: run.params, timings: undefined }),
    }))
    const saved = await store.saveItemMedia(sessionId, itemId, levelled, facts)
    await journal(ctx, sessionId, 'item.ready', itemId, { op: 'finish', finish: op, take: source.id, workflow: run.workflow }, `${frames} frames made`)
    await takeSides(ctx, sessionId, itemId, saved.rev, levelled, { frames, fps, width, height }, handle)
  }

  async function cancelById(id: string): Promise<boolean> {
    const tracked = work.get(id)
    if (!tracked?.job.running) return false
    tracked.controller.abort(new Error('Cancelled.'))
    await tracked.finished
    return true
  }

  return {
    async finish(store, sessionId, takeId, op, actor) {
      const ctx = contextOf(store, actor)
      const items = await ctx.store.items(sessionId)
      const source = items.find((item) => item.id === takeId) ?? null
      const refused = refusalOf(source, op, items)
      if (refused) throw new Error(refused)
      const take = source!
      const run = finishRunOf(take, op, Math.floor(Math.random() * 2 ** 32))
      const labelChars = (await ctx.policies).validation.labelChars
      // the place in the line is taken first, so runs start in the order they were queued
      const ticket = enterLine(ctx.workspaceId)
      let item: ScriptsItem
      try {
        item = await ctx.store.createItem(sessionId, {
          kind: 'take', state: 'queued', label: `${take.label} · ${LABELS[op]}`.slice(0, labelChars), key: take.key,
          for: { ...take.for }, inputs: [{ item: take.id, rev: take.rev, as: 'take' }],
        })
        item = await ctx.store.updateItem(sessionId, item.id, (current) => ({ ...current, basis: take.basis ?? null, finish: { from: take.id, op } }))
        track(ctx, item.id, 'Waiting for another take to finish', async (handle) => {
          try {
            await ticket.turn(handle.signal, () => handle.progress('Waiting for another take to finish'))
            await runNow(ctx, sessionId, item.id, take.id, op, run, handle)
          } finally {
            ticket.leave()
          }
        }, endItem(ctx, sessionId, item.id, op))
      } catch (error) {
        ticket.leave()
        throw error
      }
      await journal(ctx, sessionId, 'take.finish', item.id, { take: take.id, op }, 'queued')
      return item
    },

    list(): ImageJob[] {
      const now = deps.now()
      return [...work.values()].map((item) => structuredClone(item.job)).filter((job) => job.running || (job.finishedAt !== null && now - job.finishedAt < deps.keepMs))
    },

    running,

    async cancel(itemId) {
      await cancelById(itemId)
    },
  }
}

const production: Pick<ScriptsFinishDeps, 'run' | 'media' | 'level' | 'lane' | 'support'> = {
  run: runWorkflow, media, level: levelSound, lane: videoEngine,
  support: async (stages, signal, report) => {
    const { ensureEngineSupport } = await import('~/server/image-runs/support')
    await ensureEngineSupport(H3_ENGINE, { stages, signal, report })
  },
}

// Work keeps running when the user opens another workspace: it holds its own store and workspace id.
export const scriptsFinisher: ScriptsFinisher = createScriptsFinisher(
  {
    policies: readPolicies,
    workspaceId: () => {
      const active = activeWorkspace()
      if (!active) throw new Error('No workspace is open.')
      return active.storeId
    },
    announce: (workspaceId, job) => { publish(`workspace:${workspaceId}`, 'image.run', job) },
    announcePreview: (workspaceId, preview) => { publish(`workspace:${workspaceId}`, 'run.preview', preview) },
    now: Date.now, keepMs: 60_000,
    ...production,
  },
  processSingleton('scripts.finish.work', () => new Map<string, Tracked>()),
  // the line jobs.ts keeps its takes in: one video run at a time per workspace, takes and finishing runs alike
  processSingleton('scripts.line', () => new Map<string, Ticket[]>()),
)
