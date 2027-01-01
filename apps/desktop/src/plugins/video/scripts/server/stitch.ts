import { uuidv7 } from '~/lib/ids'
import { H3_FPS } from '~/lib/video/h3'
import type { ImageJob } from '~/lib/image-runs/types'
import type { JournalEntry } from '~/lib/journal/types'
import type { JsonObject } from '~/lib/json'
import type { AppPolicies } from '~/lib/policies/schema'
import { currentAgentTurn, runInTurn } from '~/server/agents/turn-context'
import { publish } from '~/server/events/bus'
import { plainArgs } from '~/server/journal'
import { media, type MediaInput } from '~/server/media/client'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import { activeWorkspace } from '~/server/workspaces/session'
import type { MediaClip, MediaJobSpec, MediaProbe } from '../../../../../../../infrastructure/media/contracts/api'
import type { Actor, FilmJoin, FilmRecipe, FilmSettings, ScriptFlow, ScriptsItem, ScriptsSession } from '../contracts/types'
import type { ScriptsStore } from './store'

/**
 * The film of Video › Scripts: every shot's chosen take, in story order, stitched into one video by the media service (cuts,
 * dissolves or dips through black between them, the takes' own sound kept). The film is a pool item of its own (kind `film`) made from
 * the takes it names; the run is tracked like a take (an `image.run` owned by the film, with progress and a stop). The media service is
 * not the GPU, so a film does not wait for the video line; one film per script is made at a time.
 */

export type ScriptsStitcher = {
  /**
   * Queues the film of a script: a `film` item (its recipe names the takes and the settings used) is created at once and returned; the
   * run fills it. Settings not given are the script's own, else the defaults. Refuses, in one sentence, a script none of whose shots
   * has a ready chosen take, and a script already being stitched.
   */
  stitch(store: ScriptsStore, sessionId: string, input: Partial<FilmSettings> | undefined, actor: Actor): Promise<ScriptsItem>
  list(): ImageJob[]
  running(itemId: string): boolean
  cancel(itemId: string): Promise<void>
}

export type ScriptsStitchDeps = {
  policies: () => Promise<AppPolicies>
  workspaceId: () => string
  announce: (workspaceId: string, job: ImageJob) => void
  now: () => number
  /** How long a finished run stays in the live list. */
  keepMs: number
  media: Pick<typeof media, 'run' | 'download' | 'cleanup'>
}

type Handle = { signal: AbortSignal; progress: (stage: string, progress?: ImageJob['progress']) => void }
type Tracked = { job: ImageJob; controller: AbortController; workspaceId: string; sessionId: string; finished: Promise<void> }
type Ctx = { store: ScriptsStore; workspaceId: string; actor: Actor; policies: Promise<AppPolicies> }
type Piece = { shot: string; scene: string; continues: boolean; take: ScriptsItem }

const ANNOUNCE_MS = 250
/** What a film is stitched with when the script has not chosen: cuts inside a scene, a dissolve of half a second between scenes. */
export const DEFAULT_FILM: FilmSettings = { within: 'cut', between: 'dissolve', overlapFrames: 12 }
const MIN_OVERLAP = 6
const MAX_OVERLAP = 48
const JOINS: readonly FilmJoin[] = ['cut', 'dissolve', 'dip']

const aborted = (error: unknown, signal: AbortSignal) => signal.aborted || (error instanceof DOMException && error.name === 'AbortError')
const plainJson = (value: unknown): JsonObject => JSON.parse(JSON.stringify(value)) as JsonObject
const bytesOf = async (stream: ReadableStream<Uint8Array>) => new Uint8Array(await new Response(stream).arrayBuffer())

/** The settings a film is made with: the asked ones over the script's own over the defaults, each kept in its range. */
export function filmSettingsOf(session: ScriptsSession, input?: Partial<FilmSettings>): FilmSettings {
  const base = { ...DEFAULT_FILM, ...session.settings.film, ...input }
  const join = (value: unknown, fallback: FilmJoin): FilmJoin => JOINS.includes(value as FilmJoin) ? value as FilmJoin : fallback
  const frames = Number.isFinite(base.overlapFrames) ? Math.round(base.overlapFrames) : DEFAULT_FILM.overlapFrames
  return { within: join(base.within, DEFAULT_FILM.within), between: join(base.between, DEFAULT_FILM.between), overlapFrames: Math.min(MAX_OVERLAP, Math.max(MIN_OVERLAP, frames)) }
}

/** The shots in story order (scenes in order, each scene's shots in order), each with its chosen take when that is ready, else null. */
function storyTakes(session: ScriptsSession, items: readonly ScriptsItem[]): { shot: ScriptsSession['shots'][number]; take: ScriptsItem | null }[] {
  const byId = new Map(items.map((item) => [item.id, item]))
  const out: { shot: ScriptsSession['shots'][number]; take: ScriptsItem | null }[] = []
  for (const scene of session.scenes) {
    for (const shot of session.shots) {
      if (shot.scene !== scene.id) continue
      const take = shot.chosenTake ? byId.get(shot.chosenTake) ?? null : null
      out.push({ shot, take: take && take.state === 'ready' && take.media?.type === 'video' ? take : null })
    }
  }
  return out
}

/** How many of the previous take's last frames a take opened with (recorded on the take), else 0 when it was not made as a continuation. */
function continuedFrames(take: ScriptsItem): number {
  const recorded = (take.recipe as { continued?: { frames?: unknown } | null } | null)?.continued ?? take.basis?.continued
  const frames = recorded?.frames
  return typeof frames === 'number' && Number.isFinite(frames) && frames > 0 ? Math.round(frames) : 0
}

/**
 * The clips of the assembly: the first plain, the others joined as the settings say. A continued take is always a plain cut that drops
 * the frames it repeats from the take before; a shot that only continues, with no continuation recorded, drops its repeated first frame.
 * In a continuous script the joins inside a scene are always cuts.
 */
export function filmClips(pieces: readonly Piece[], settings: FilmSettings, flow: ScriptFlow = 'shots'): MediaClip[] {
  return pieces.map((piece, at): MediaClip => {
    const input = `clip-${at + 1}.mp4`
    if (at === 0) return { input }
    const before = pieces[at - 1]!
    const continued = continuedFrames(piece.take)
    if (continued) return { input, transition: 'cut', trimStartFrames: continued }
    if (piece.continues) return { input, transition: 'cut', trimStartFrames: 1 }
    const within = piece.scene === before.scene
    const join = within ? (flow === 'continuous' ? 'cut' : settings.within) : settings.between
    if (join === 'cut') return { input, transition: 'cut' }
    // the overlap stays shorter than both clips, or the join is a cut
    const shortest = Math.min(before.take.media?.frames ?? 0, piece.take.media?.frames ?? 0)
    const overlapFrames = Math.min(settings.overlapFrames, shortest - 2)
    return overlapFrames < 1 ? { input, transition: 'cut' } : { input, transition: join, overlapFrames }
  })
}

/** The film of a script's takes, tracked like a take. */
export function createScriptsStitcher(deps: ScriptsStitchDeps, work: Map<string, Tracked> = new Map()): ScriptsStitcher {
  const running = (id: string) => Boolean(work.get(id)?.job.running)

  /** Runs `body` as a tracked job of the film; `end` records a failure or a stop on the item. */
  function track(ctx: Ctx, sessionId: string, targetId: string, label: string, body: (handle: Handle) => Promise<void>, end: (outcome: { status: 'failed' | 'cancelled'; error: string | null }) => Promise<void>): Tracked {
    const controller = new AbortController()
    const job: ImageJob = {
      id: crypto.randomUUID(), ownerId: targetId, outputId: targetId, kind: 'generate', phase: 'queued', running: true, stage: label, progress: null,
      startedAt: deps.now(), finishedAt: null, error: null, retryable: undefined,
    }
    const tracked: Tracked = { job, controller, workspaceId: ctx.workspaceId, sessionId, finished: Promise.resolve() }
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
        const moved = job.phase !== 'running' || job.stage !== stage
        job.phase = 'running'
        job.stage = stage
        job.progress = progress && progress.max > 0 ? progress : null
        announce(moved)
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
        job.error = cancelled ? null : ((error instanceof Error ? error.message : String(error ?? '')).trim() || 'The stitching failed and the media service gave no reason.').slice(0, errorChars)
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

  /** The film's run: the takes' files assembled by the media service, measured, saved with a poster. */
  async function runNow(ctx: Ctx, sessionId: string, itemId: string, pieces: readonly Piece[], settings: FilmSettings, flow: ScriptFlow, canvas: { width: number; height: number }, handle: Handle): Promise<void> {
    const { store } = ctx
    await store.updateItem(sessionId, itemId, (item) => ({ ...item, state: 'running', error: null }))
    handle.progress('Reading the takes')
    const inputs: MediaInput[] = []
    for (const [at, piece] of pieces.entries()) {
      const bytes = await store.readItemMedia(sessionId, piece.take.id, piece.take.rev)
      if (!bytes) throw new Error(`"${piece.take.label}" has no file in the workspace.`)
      inputs.push({ name: `clip-${at + 1}.mp4`, bytes })
      handle.signal.throwIfAborted()
    }
    const spec: MediaJobSpec = {
      op: 'assemble', clips: filmClips(pieces, settings, flow), fps: H3_FPS, size: canvas, codec: 'h264', quality: 'final', clipAudio: 'keep', output: 'film.mp4',
    }
    handle.progress('Stitching the film')
    const jobId = `scripts-film-${uuidv7()}`
    const film = (await mediaJob(ctx, handle, jobId, spec, inputs, ['film.mp4'])).files[0]
    handle.signal.throwIfAborted()
    if (!film?.length) throw new Error('The media service did not return the film.')
    handle.progress('Measuring the film')
    const probed = (await mediaJob(ctx, handle, `${jobId}-probe`, { op: 'probe', input: 'film.mp4' }, [{ name: 'film.mp4', bytes: film }], []).catch(() => null))?.probe?.video
    const frames = probed?.frames && probed.frames > 0 ? probed.frames : 0
    const fps = probed?.fps && probed.fps > 0 ? Math.round(probed.fps) : H3_FPS
    const seconds = Math.round((frames / fps) * 100) / 100
    const facts = { type: 'video' as const, ext: 'mp4', contentType: 'video/mp4', width: canvas.width, height: canvas.height, frames, fps, seconds, hasAudio: true }
    handle.progress('Saving the film')
    const saved = await store.saveItemMedia(sessionId, itemId, film, facts)
    await journal(ctx, sessionId, 'item.ready', itemId, { op: 'stitch', shots: pieces.length }, `${frames} frames, ${seconds} s`)
    handle.progress('Cutting the poster')
    const poster = (await mediaJob(ctx, handle, `${jobId}-poster`, { op: 'thumbnail', input: 'film.mp4', at: 0, size: canvas, output: 'poster.jpg' }, [{ name: 'film.mp4', bytes: film }], ['poster.jpg'])).files[0]
    if (!poster?.length) throw new Error('The media service did not return the poster.')
    await store.saveItemSide(sessionId, itemId, saved.rev, 'poster.jpg', poster)
  }

  return {
    async stitch(store, sessionId, input, actor) {
      // workspaceId() throws when no workspace is open
      const workspaceId = deps.workspaceId()
      const policies = deps.policies()
      void policies.catch(() => {})
      const ctx: Ctx = { store: store.capture(), workspaceId, actor, policies }
      for (const tracked of work.values()) {
        if (tracked.job.running && tracked.sessionId === sessionId && tracked.workspaceId === workspaceId) throw new Error('A film is already being made for this script. Wait for it or stop it first.')
      }
      const session = await ctx.store.session(sessionId)
      if (!session) throw new Error('That script does not exist.')
      const items = await ctx.store.items(sessionId)
      const story = storyTakes(session, items)
      const pieces: Piece[] = story.flatMap(({ shot, take }) => take ? [{ shot: shot.id, scene: shot.scene, continues: shot.continues, take }] : [])
      if (!pieces.length) throw new Error('No shot has a take to stitch yet: make and choose a take for at least one shot first.')
      const skipped = story.filter(({ take }) => !take).map(({ shot }) => shot.id)
      const settings = filmSettingsOf(session, input)
      const recipe: FilmRecipe = { kind: 'film', ...settings, takes: pieces.map((piece) => ({ shot: piece.shot, item: piece.take.id, rev: piece.take.rev })), skipped }
      const labelChars = (await policies).validation.labelChars
      const item = await ctx.store.createItem(sessionId, {
        kind: 'film', state: 'queued', label: `Film · ${pieces.length} ${pieces.length === 1 ? 'shot' : 'shots'}`.slice(0, labelChars),
        recipe: plainJson(recipe), inputs: pieces.map((piece) => ({ item: piece.take.id, rev: piece.take.rev, as: 'take' })),
      })
      track(ctx, sessionId, item.id, 'Stitching the film', async (handle) => {
        await runNow(ctx, sessionId, item.id, pieces, settings, session.settings.flow ?? 'shots', { ...session.settings.canvas }, handle)
      }, async (outcome) => {
        await ctx.store.updateItem(sessionId, item.id, (current) => {
          if (current.state === 'ready') return current
          return { ...current, state: current.media ? 'ready' : outcome.status, error: outcome.status === 'failed' ? outcome.error : null }
        }).catch(() => {})
        await journal(ctx, sessionId, outcome.status === 'failed' ? 'item.failed' : 'item.cancelled', item.id, { what: 'stitch' }, outcome.error)
      })
      await journal(ctx, sessionId, 'film.stitch', item.id, { shots: pieces.length, skipped: skipped.length, ...settings }, 'queued')
      return item
    },

    list(): ImageJob[] {
      const now = deps.now()
      return [...work.values()].map((item) => structuredClone(item.job)).filter((job) => job.running || (job.finishedAt !== null && now - job.finishedAt < deps.keepMs))
    },

    running,

    async cancel(itemId) {
      const tracked = work.get(itemId)
      if (!tracked?.job.running) return
      tracked.controller.abort(new Error('Cancelled.'))
      await tracked.finished
    },
  }
}

// Work keeps running when the user opens another workspace: it holds its own store and workspace id.
export const scriptsStitcher: ScriptsStitcher = createScriptsStitcher(
  {
    policies: readPolicies,
    workspaceId: () => {
      const active = activeWorkspace()
      if (!active) throw new Error('No workspace is open.')
      return active.storeId
    },
    announce: (workspaceId, job) => { publish(`workspace:${workspaceId}`, 'image.run', job) },
    now: Date.now, keepMs: 60_000,
    media,
  },
  processSingleton('scripts.stitch.work', () => new Map<string, Tracked>()),
)
