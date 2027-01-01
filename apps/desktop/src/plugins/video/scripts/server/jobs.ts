import { DEFAULT_SPARSE } from '~/lib/h3/presets'
import { uuidv7 } from '~/lib/ids'
import type { AppCatalog } from '~/lib/catalog/schema'
import { engineRegistry } from '~/lib/engines'
import type { EventPayloads } from '~/lib/events/contract'
import type { H3MediaLookup, H3Sampling } from '~/lib/h3/types'
import type { ImageJob } from '~/lib/image-runs/types'
import type { JournalEntry } from '~/lib/journal/types'
import type { JsonObject } from '~/lib/json'
import { createStageTimer } from '~/lib/jobs/stage-timer'
import type { AppPolicies } from '~/lib/policies/schema'
import { currentAgentTurn, runInTurn } from '~/server/agents/turn-context'
import { readCatalog } from '~/server/catalog/store'
import type { PreviewFrame } from '~/server/comfy/client'
import { fitToCanvas } from '~/server/cutout'
import { publish } from '~/server/events/bus'
import { BLOCKING_LAYOUT, enginePresets, latentKeyOf, planShot, runH3Spec, shotModels, specInputs } from '~/server/h3/run-shot'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { media, type MediaInput } from '~/server/media/client'
import {
  createPictureRunner, defaultPictureDeps, type EditJob, type GenerateJob, type PictureInput, type PictureJob, type PictureResult, type PictureRunner,
} from '~/server/picture-jobs'
import { plainArgs } from '~/server/journal'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import { trackTake } from '~/server/vision/track'
import { H3_ENGINE, type H3Media, resolveH3Loras } from '~/server/video/h3'
import { REFERENCE_VOICE_SECONDS, referenceTail, referenceVoice } from '~/server/video/reference-tail'
import { activeWorkspace } from '~/server/workspaces/session'
import type { MediaJobSpec, MediaProbe } from '../../../../../../../infrastructure/media/contracts/api'
import { layoutTrack } from '~/lib/h3/blocking'
import { ANTI_BURN } from '~/lib/h3/loras'
import { jobChoice } from './pictures'
import type { Actor, EngineChoice, EntityKind, ItemCheck, ScriptsItem, ScriptsSession, ScriptsSettings } from '../contracts/types'
import { applyChange } from '../domain/changes'
import { expectationsOf, peopleCheckOf, type PeopleExpectation, takeCheck } from '../domain/check'
import { continuesOf, deriveShot, needsStandardTools, specOf, type DerivedShot } from '../domain/derive'
import { DEFAULT_EDIT_ENGINE } from '../domain/defaults'
import { flattenLoras, type LoraEntry } from '~/lib/image-inference/loras'
import type { ScriptsStore } from './store'

/**
 * Video › Scripts' live work: drawings, composed frames and takes, each filling the pool item its service created. Pictures
 * run through the shared picture jobs on the image runs (any card, four at a time per workspace); takes render on the video lane one at a
 * time per workspace, in the order they were queued, and get their poster and last frame from the media service. Each piece of work is
 * owned by the workspace it started in (the store, the policies and the workspace id are captured with the request), keeps running when
 * the user opens another workspace, can be stopped, and is shown as `image.run` events whose ownerId is the item. An item whose work
 * fails keeps its record with the engine's own words; a stopped one is cancelled; an item that already has a file stays usable.
 */

/**
 * `reframe`: the frame's base is a reference, not the place, so the result is a new frame drawn around it.
 */
/**
 * `loras`: the script's adult picture LoRAs for a bare drawing. `engine`/`model`: a generation drawn on another
 * engine than the script's drawing engine (a bare reference on the adult model); absent: the drawing engine and its model. They apply to
 * an edit too (then over the script's edit engine and model). `textEncoder`: the encoder of that engine (null: its standard one).
 */
/** The steps, VAE, passes and sampling the resolved setup set for a job, carried with its work (`negative` already joined: a drawing's own first). */
export type Tuning = Partial<Pick<EngineChoice, 'steps' | 'vae' | 'refine' | 'face' | 'sampler' | 'scheduler' | 'cfg' | 'negative'>>

/** The tuning fields of a choice that are set, with `negative` put after a piece's own. */
export function tuningOf(choice: Tuning, own?: string | null): Tuning {
  const negative = [own, choice.negative].map((text) => text?.trim()).filter(Boolean).join(', ')
  const { steps, vae, refine, face, sampler, scheduler, cfg } = choice
  return {
    ...steps != null ? { steps } : {}, ...vae != null ? { vae } : {}, ...refine ? { refine } : {}, ...face ? { face } : {},
    ...sampler ? { sampler } : {}, ...scheduler ? { scheduler } : {}, ...cfg != null ? { cfg } : {}, ...negative ? { negative } : {},
  }
}

/**
 * `safe`: the picture shows someone the story does not state is an adult, so it runs on the engine's standard text encoder with no
 * LoRAs at all, whatever the work names (domain/derive.ts `needsStandardTools`).
 */
export type DrawWork = Tuning & {
  item: string; mode: 'generate' | 'edit'; prompt: string; source: string | null; references: string[]; seed: number; loras?: LoraEntry[]
  engine?: string; model?: string | null; textEncoder?: string | null; safe?: boolean
  /** exactly the people the drawing shows (a character's picture one, any other none): counted once made (absent: not counted) */
  expected?: PeopleExpectation
}
/** `engine`, `model`, `textEncoder` and `loras`: the editing job's setup as the service resolved it, the shot's own LoRAs after the job's; `safe` as a drawing's. */
export type FrameWork = Tuning & {
  item: string; shot: string; role: 'first' | 'last'; instruction: string; base: string | null; references: string[]; seed: number; reframe?: boolean; loras?: LoraEntry[]
  engine?: string; model?: string | null; textEncoder?: string | null; safe?: boolean
  /** the people the frame's state and framing can show: the picture is counted against it once made (absent: not counted) */
  expected?: PeopleExpectation
}

/** Work on the safe path keeps none of its LoRAs and no text encoder of its own. */
const safely = <T extends { loras?: LoraEntry[]; textEncoder?: string | null; safe?: boolean }>(piece: T): T => piece.safe ? { ...piece, loras: [], textEncoder: null } : piece
export type RenderWork = { item: string; shot: string; seed: number }

export type ScriptsJobs = {
  draw(store: ScriptsStore, sessionId: string, work: DrawWork[], actor: Actor): Promise<void>
  frame(store: ScriptsStore, sessionId: string, work: FrameWork[], actor: Actor): Promise<void>
  render(store: ScriptsStore, sessionId: string, work: RenderWork[], actor: Actor): Promise<void>
  list(): ImageJob[]
  running(itemId: string): boolean
  /** Resolves when the item's work has ended (at once when none runs). */
  whenDone(itemId: string): Promise<void>
  cancel(itemId: string): Promise<void>
  cancelSession(sessionId: string): Promise<void>
  cancelAll(reason: string, workspaceId?: string): Promise<void>
}

const ANNOUNCE_MS = 250
/** The edit engine: Qwen-Image 2.1 Edit. */
/** The edit engine when a script names none: Qwen-Image 2.1. */
/** The side of a take that holds its last frame; a media key `<item>#end` reads it. */
const END_SIDE = 'end.png'
const END_SUFFIX = '#end'
/** The side of a take that holds its AV latent; a media key `<item>#latent` names it. */
const LATENT_SIDE = 'latent.safetensors'
const LATENT_SUFFIX = '#latent'
/**
 * The shape of a drawing by kind, drawn at the model's own size of it (Weightroom's sizes: the app has none of its own): a person
 * upright, an object or a worn thing square (one item alone), a place in the script's own canvas shape (null here), since its plate becomes the shots' background.
 */
const DRAW_ASPECT: Record<EntityKind, string | null> = { character: '2:3', outfit: '1:1', object: '1:1', place: null }
/**
 * The video engine's choices of a script for one task: its checkpoint over the preset's, its LoRAs after the preset's, and the steps,
 * sampler, scheduler and shifts it sets over the preset's, marked as the user's so the lines and speed rules keep them.
 */
function videoChoice(video: (Omit<NonNullable<ScriptsSettings['video']>, 'loras'> & { loras: { name: string; strength: number }[] }) | undefined, task: 'frames' | 'references'): { overrides?: Partial<H3Sampling>; loras?: { name: string; strength: number }[] } {
  const model = video?.[task] ?? null
  const set: Partial<H3Sampling> = {
    ...video?.steps != null ? { steps: video.steps } : {}, ...video?.sampler ? { sampler: video.sampler } : {},
    ...video?.scheduler ? { scheduler: video.scheduler } : {}, ...video?.shift ? { shift: { ...video.shift } } : {},
    ...video?.attention ? { attention: video.attention } : {}, ...video?.refDetail ? { refDetail: video.refDetail } : {},
  }
  // sparse: false is dense attention, a method its settings over the node's own; absent keeps the preset's
  const sparse: Partial<H3Sampling> = video?.sparse === false ? { sparse: null } : video?.sparse ? { sparse: { ...DEFAULT_SPARSE, ...video.sparse } } : {}
  const fixed = { steps: set.steps !== undefined, sampler: set.sampler !== undefined, scheduler: set.scheduler !== undefined, shift: set.shift !== undefined }
  const overrides: Partial<H3Sampling> = { ...model ? { model, stage: null } : {}, ...set, ...sparse, ...Object.keys(set).length ? { fixed } : {} }
  return { ...Object.keys(overrides).length ? { overrides } : {}, ...video?.loras.length ? { loras: video.loras } : {} }
}

/** The pictures the node reads at the canvas's exact shape; we fit them to it first. */
const FITTED = /^(first|last|guide_\d+)$/

/** The text encoder a picture on `engine` runs with: the script's own when it is for that engine (its drawing engine). */
/** What a drawing's record keeps of how it was asked for once its picture is made (domain/derive.ts `drawingStale` reads it). */
function askedFor(recipe: JsonObject | null): JsonObject {
  const kept: JsonObject = {}
  for (const key of ['made', 'drawingKey', 'frameKey', 'own', 'by', 'dressed'] as const) if (recipe?.[key] !== undefined && recipe[key] !== null) kept[key] = recipe[key]!
  return kept
}

export type ScriptsJobDeps = {
  policies: () => Promise<AppPolicies>
  catalog: () => Promise<AppCatalog>
  workspaceId: () => string
  announce: (workspaceId: string, job: ImageJob) => void
  /** Publishes a live preview frame of a run (`run.preview`) beside its `image.run`; without it the frames are not published. */
  announcePreview?: (workspaceId: string, preview: EventPayloads['run.preview']) => void
  now: () => number
  /** How long a finished run stays in the live list. */
  keepMs: number
  /** Pictures of any engine (default: the shared picture runner on the shared image runs). */
  pictures: Pick<PictureRunner, 'run'>
  /** What a shot's render is made of, and its H3 spec (default: the derivation, domain/derive.ts). */
  derive: typeof deriveShot
  specOf: typeof specOf
  /** A spec planned and compiled (default: the shared shot planner). */
  plan: typeof planShot
  /** One compiled spec to a levelled video (default: the shared shot runner). */
  runShot: typeof runH3Spec
  media: Pick<typeof media, 'run' | 'download' | 'cleanup'>
  /** A take read into its vision track for the rules check (default: the shared tracker); absent: takes are not checked. */
  track?: typeof trackTake
  /** Pictures a workspace has in flight at once (the rest wait their turn). */
  pictureSlots: number
  /**
   * The people vision finds in one picture (default: the vision service's reading of it); absent: pictures and take ends are not
   * counted. A throw means it cannot count now.
   */
  countPeople?: (png: Uint8Array, signal: AbortSignal) => Promise<number>
  /** Whether the open workspace allows adult content (its NSFW setting); absent: it does not. */
  nsfwAllowed?: () => Promise<boolean>
  /**
   * The loader names the open workspace's NSFW setting hides: a LoRA among them is left out of a run rather than failing it, so the
   * NSFW switch alone turns adult LoRAs off everywhere (absent: nothing is left out).
   */
  hiddenModels?: () => Promise<ReadonlySet<string>>
}

/** A run's LoRAs without the ones the workspace hides: a LoRA, or a merged group's members (a group left empty goes). */
function withoutHidden<T>(loras: readonly T[] | undefined, hidden: ReadonlySet<string>): T[] {
  return (loras ?? []).flatMap((one) => {
    const step = one as { name?: string; kind?: string; members?: { name: string }[] }
    if (step.kind === 'group' && step.members) {
      const members = step.members.filter((member) => !hidden.has(member.name))
      return members.length ? [{ ...step, members } as T] : []
    }
    return step.name && hidden.has(step.name) ? [] : [one]
  })
}

/** A handle on a tracked job: its stop signal, how it reports and its live preview frames. A stage starting "Waiting" or "Queued" reads as queued. */
type Handle = { signal: AbortSignal; progress: (stage: string, progress?: ImageJob['progress']) => void; preview: (frame: PreviewFrame) => void }
type Tracked = { job: ImageJob; controller: AbortController; workspaceId: string; sessionId: string; finished: Promise<void> }
type Outcome = { status: 'failed' | 'cancelled'; error: string | null }
/** Everything a request needs to outlive itself: the workspace's store and id, who asked, and the accepted policies. */
type Ctx = { store: ScriptsStore; workspaceId: string; actor: Actor; policies: Promise<AppPolicies> }
/** One take's place in its workspace's line: waiting its turn, or rendering. */
type Ticket = { running: boolean; start: (() => void) | null }

const aborted = (error: unknown, signal: AbortSignal) => signal.aborted || (error instanceof DOMException && error.name === 'AbortError')

/** Plain JSON out of a value made of plain data, for a recipe. */
const plainJson = (value: unknown): JsonObject => JSON.parse(JSON.stringify(value)) as JsonObject

/** The recipe a finished picture keeps: how it was made, exactly. */
function pictureRecipe(result: PictureResult): JsonObject {
  return plainJson({
    kind: result.kind, engine: result.engine, workflow: result.workflow, models: result.models, loras: result.loras, prompt: result.prompt, seed: result.seed, params: result.params,
  })
}

/** The facts the H3 checks need about a media key: an item's file, or its `#end` side (a picture the size of the take). */
function mediaLookup(items: readonly ScriptsItem[]): H3MediaLookup {
  const byId = new Map(items.map((item) => [item.id, item]))
  return (key) => {
    const end = key.endsWith(END_SUFFIX)
    const latent = key.endsWith(LATENT_SUFFIX)
    const facts = byId.get(end ? key.slice(0, -END_SUFFIX.length) : latent ? key.slice(0, -LATENT_SUFFIX.length) : key)?.media
    if (!facts) return null
    return {
      kind: end ? 'image' : facts.type, width: facts.width, height: facts.height, ...end ? {} : { frames: facts.frames, seconds: facts.seconds, hasAudio: facts.hasAudio },
    }
  }
}

/** The reasons a shot cannot render, as one sentence: the rules it breaks, then the inputs that are missing. */
function refusal(derived: DerivedShot): string {
  const inputs = [...derived.references, derived.first, derived.last, ...derived.voices]
  const reasons = [
    ...derived.problems.filter((problem) => problem.level === 'error').map((problem) => problem.message),
    ...inputs.flatMap((input) => input?.problem ? [input.problem] : []),
  ]
  const text = [...new Set(reasons.map((reason) => reason.trim().replace(/[.\s]+$/, '')).filter(Boolean))].join('. ')
  return `Shot ${derived.number} cannot render yet: ${text || 'its drawings are not all drawn'}.`
}

/**
 * The work of Video › Scripts: every job runs here, tracked by item id. Takes of a workspace render one at a time through a ticketed
 * line (a ticket is taken the moment the take is queued, so they start in queue order).
 */
export function createScriptsJobs(
  deps: ScriptsJobDeps,
  work: Map<string, Tracked> = new Map(),
  line: Map<string, Ticket[]> = new Map(),
  slots: Map<string, { running: number; waiting: (() => void)[] }> = new Map(),
): ScriptsJobs {
  function contextOf(store: ScriptsStore, actor: Actor): Ctx {
    // workspaceId() throws when no workspace is open
    const workspaceId = deps.workspaceId()
    const policies = deps.policies()
    void policies.catch(() => {})
    return { store: store.capture(), workspaceId, actor, policies }
  }

  const running = (id: string) => Boolean(work.get(id)?.job.running)

  /** Runs `body` as a tracked job of `targetId`; `end` records a failure or a stop on the item. */
  function track(ctx: Ctx, sessionId: string, targetId: string, kind: ImageJob['kind'], label: string, body: (handle: Handle) => Promise<void>, end: (outcome: Outcome) => Promise<void>): Tracked {
    if (running(targetId)) throw new Error('This is already being made. Wait for it or stop it first.')
    const controller = new AbortController()
    const job: ImageJob = {
      id: crypto.randomUUID(), ownerId: targetId, outputId: targetId, kind, phase: 'queued', running: true, stage: label, progress: null,
      startedAt: deps.now(), finishedAt: null, error: null, retryable: undefined,
    }
    const tracked: Tracked = { job, controller, workspaceId: ctx.workspaceId, sessionId, finished: Promise.resolve() }
    // a new stage goes out at once; progress within a stage at most every ANNOUNCE_MS, the latest kept (ComfyUI can report many
    // steps a second, and every tab on the workspace redraws for each)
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
      // a frame goes out with the ids alone: the job record is not sent again for every frame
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

  /** What a stopped or failed piece of work leaves on its item: a failure keeps its reason; an item with an earlier revision stays usable. */
  const endItem = (ctx: Ctx, sessionId: string, itemId: string, what: string) => async (outcome: Outcome): Promise<void> => {
    await ctx.store.updateItem(sessionId, itemId, (item) => {
      // finished already: a later step (the poster) was stopped or failed, which never fails the item
      if (item.state === 'ready') return item
      return { ...item, state: item.media ? 'ready' : outcome.status, error: outcome.status === 'failed' ? outcome.error : null }
    }).catch(() => {})
    await journal(ctx, sessionId, outcome.status === 'failed' ? 'item.failed' : 'item.cancelled', itemId, { what }, outcome.error)
  }

  /** Takes a place in the workspace's line, at once: call it first thing, so places follow the order takes were queued. */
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
    /** Gives the place up (done, failed or stopped) and lets the next take go. */
    const leave = (): void => {
      const current = line.get(workspaceId)
      if (!current) return
      const at = current.indexOf(ticket)
      if (at >= 0) current.splice(at, 1)
      if (!current.length) line.delete(workspaceId)
      pump()
    }
    return {
      /** Resolves when it is this take's turn, rejects when stopped first. */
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

  /** At most `pictureSlots` pictures of a workspace in flight at once; the rest wait their turn in order. */
  async function withSlot<T>(workspaceId: string, signal: AbortSignal, waiting: () => void, body: () => Promise<T>): Promise<T> {
    const slot = slots.get(workspaceId) ?? { running: 0, waiting: [] }
    slots.set(workspaceId, slot)
    signal.throwIfAborted()
    if (slot.running < deps.pictureSlots) slot.running++
    else {
      waiting()
      await new Promise<void>((resolve, reject) => {
        // a slot is handed over on release (running stays counted), so a newcomer never overtakes the queue
        const turn = () => { signal.removeEventListener('abort', leave); resolve() }
        const leave = () => { const at = slot.waiting.indexOf(turn); if (at >= 0) slot.waiting.splice(at, 1); reject(signal.reason) }
        slot.waiting.push(turn)
        signal.addEventListener('abort', leave, { once: true })
      })
    }
    try {
      return await body()
    } finally {
      const next = slot.waiting.shift()
      if (next) next()
      else slot.running--
    }
  }

  // ---- pictures -------------------------------------------------------------------------------

  /** A picture of the pool as bytes, with the item. */
  async function readPicture(ctx: Ctx, sessionId: string, itemId: string, what: string): Promise<{ item: ScriptsItem; input: PictureInput }> {
    // "<take>#end" is a take's last frame (its end side), named after the take
    const end = itemId.endsWith(END_SUFFIX)
    const id = end ? itemId.slice(0, -END_SUFFIX.length) : itemId
    const item = await ctx.store.item(sessionId, id)
    if (!item) throw new Error(`The ${what} is no longer in the pool.`)
    const bytes = item.state !== 'ready' ? null : end ? await ctx.store.readItemSide(sessionId, item.id, item.rev, END_SIDE) : await ctx.store.readItemMedia(sessionId, id)
    if (!bytes) throw new Error(`The ${what} "${item.label}" has no picture to read.`)
    return { item, input: { name: end ? `${item.id}.png` : `${item.id}.${item.media?.ext ?? 'png'}`, bytes } }
  }

  /** An edit on Qwen-Image 2.1 Edit: the picture to change, the references as images 2…, the instruction. */
  async function editOf(
    ctx: Ctx, sessionId: string, source: string, references: readonly string[], instruction: string, seed: number, size: string | null, options: { reframe?: boolean; loras?: LoraEntry[]; engine?: string; model?: string | null; textEncoder?: string | null; tuning?: Tuning; safe?: boolean } = {},
  ): Promise<{ job: EditJob; used: { item: ScriptsItem; as: string }[] }> {
    // the work names what it runs on (the service resolved the job's setup); work that names nothing runs on the script's editing job
    const session = await ctx.store.session(sessionId)
    const chosen = options.engine ? { engine: options.engine, model: options.model ?? null, loras: [], textEncoder: options.textEncoder ?? null, ...options.tuning } : session ? await jobChoice(session, 'edit') : null
    // the safe path keeps none of the job's LoRAs and no text encoder of its own
    const choice = chosen && options.safe ? { ...chosen, loras: [], textEncoder: null } : chosen
    const engine = choice?.engine ?? DEFAULT_EDIT_ENGINE
    const model = choice?.model ?? null
    const textEncoder = choice?.textEncoder ?? null
    const loras = [...choice?.loras ?? [], ...(options.loras ?? []).filter((lora) => !choice?.loras.some((other) => other.name === lora.name))]
    const base = await readPicture(ctx, sessionId, source, 'picture to change')
    const used = [{ item: base.item, as: 'source' }]
    const refs: PictureInput[] = []
    for (const [index, id] of references.entries()) {
      const read = await readPicture(ctx, sessionId, id, 'reference picture')
      refs.push(read.input)
      used.push({ item: read.item, as: `reference ${index + 1}` })
    }
    // a source of another shape than the one asked for ("1344:768") is drawn again around it; the same shape keeps its frame
    const shape = size && isCompletePng(base.input.bytes) ? pngSize(base.input.bytes) : null
    const wanted = size ? /^(\d+)\s*[:x]\s*(\d+)$/.exec(size) : null
    const reframe = options.reframe || (shape && wanted && Math.abs(shape.width / shape.height - Number(wanted[1]) / Number(wanted[2])) > 0.01)
    return {
      used,
      job: {
        op: 'edit', engine, ...model ? { model } : {}, instruction, seed, image: base.input, references: refs, ...size ? { size } : {}, ...reframe ? { fit: 'reframe' as const } : {},
        ...textEncoder ? { textEncoder } : {}, loras,
        ...choice?.steps != null ? { steps: choice.steps } : {}, ...choice?.sampler ? { sampler: choice.sampler } : {}, ...choice?.scheduler ? { scheduler: choice.scheduler } : {}, ...choice?.cfg != null ? { cfg: choice.cfg } : {}, ...choice?.negative?.trim() ? { negative: choice.negative.trim() } : {},
      },
    }
  }

  /** The loader names the workspace hides now (none when they cannot be read: the run's own admission still checks). */
  const hiddenNow = async (): Promise<ReadonlySet<string>> => await deps.hiddenModels?.().catch(() => new Set<string>()) ?? new Set<string>()

  /** Runs one picture job and keeps its PNG as the item's file, with the recipe and the inputs it was made from. */
  /** Runs one picture job and answers its PNG and how it was made, keeping nothing yet. */
  async function runPicture(ctx: Ctx, itemId: string, asked: PictureJob, handle: Handle): Promise<{ png: Uint8Array; outcome: PictureResult }> {
    const policies = await ctx.policies
    // a LoRA the workspace's NSFW setting hides is left out, so the picture is made without it instead of being refused
    const hidden = await hiddenNow()
    const job = (asked.op === 'generate' || asked.op === 'edit') && hidden.size && 'loras' in asked ? { ...asked, loras: withoutHidden<unknown>(asked.loras as readonly unknown[] | undefined, hidden) } as PictureJob : asked
    let made: { png: Uint8Array; outcome: PictureResult } | null = null
    await withSlot(ctx.workspaceId, handle.signal, () => handle.progress('Waiting for the pictures before it'), async () => {
      handle.progress('Planning the picture')
      await deps.pictures.run(job, {
        ownerId: itemId, workspaceId: ctx.workspaceId, policies, signal: handle.signal, progress: handle.progress,
        save: async (png, outcome) => {
          if (!isCompletePng(png)) throw new Error('The picture came back damaged.')
          made = { png, outcome }
        },
      })
    })
    if (!made) throw new Error('The picture run ended with no picture.')
    return made
  }

  /** Keeps a made picture as the item's file, with the recipe and the inputs it was made from (and a check, when one was made). */
  async function keepPicture(ctx: Ctx, sessionId: string, itemId: string, made: { png: Uint8Array; outcome: PictureResult }, used: { item: ScriptsItem; as: string }[], check?: ItemCheck): Promise<void> {
    const size = pngSize(made.png)
    // the record first (the item is still running), then the file, which makes it ready
    await ctx.store.updateItem(sessionId, itemId, (item) => ({
      ...item, recipe: { ...pictureRecipe(made.outcome), ...askedFor(item.recipe) }, inputs: used.map(({ item: source, as }) => ({ item: source.id, rev: source.rev, as })), ...check ? { check } : {},
    }))
    await ctx.store.saveItemMedia(sessionId, itemId, made.png, { type: 'image', ext: 'png', contentType: 'image/png', width: size.width, height: size.height })
    await journal(ctx, sessionId, 'item.ready', itemId, { op: made.outcome.kind }, `${made.outcome.kind} made (seed ${made.outcome.seed})`)
  }

  /** Runs one picture job and keeps its PNG as the item's file. */
  async function makePicture(ctx: Ctx, sessionId: string, itemId: string, asked: PictureJob, used: { item: ScriptsItem; as: string }[], handle: Handle): Promise<void> {
    await keepPicture(ctx, sessionId, itemId, await runPicture(ctx, itemId, asked, handle), used)
  }

  /** The people vision finds in one picture, or null when it cannot count (vision unavailable): the picture then stands. */
  async function peopleIn(ctx: Ctx, sessionId: string, itemId: string, png: Uint8Array, handle: Handle): Promise<number | null> {
    if (!deps.countPeople) return null
    handle.progress('Counting the people')
    try {
      return await deps.countPeople(png, handle.signal)
    } catch (error) {
      if (aborted(error, handle.signal)) throw error
      await journal(ctx, sessionId, 'item.counted', itemId, {}, `The people could not be counted: ${error instanceof Error ? error.message : String(error)}`)
      return null
    }
  }

  /**
   * A scene drawing made and counted: more people than its state and framing can show (a duplicate, an invented person) makes it once
   * more with a new seed, and the later one is kept unless it is over too and the first is not (it never is: the first was over);
   * never a third. Fewer is only noted. The count is the item's rules check, with the numbers.
   */
  /**
   * `exact`: a reference drawing, whose count must be exactly what it shows (one person, or nobody): under is wrong too, redone once
   * and flagged; a scene drawing (not exact) only notes being under.
   */
  async function makeCountedFrame(ctx: Ctx, sessionId: string, itemId: string, job: PictureJob, used: { item: ScriptsItem; as: string }[], handle: Handle, expected: PeopleExpectation, exact = false): Promise<void> {
    let made = await runPicture(ctx, itemId, job, handle)
    let count = await peopleIn(ctx, sessionId, itemId, made.png, handle)
    const counts = count === null ? [] : [count]
    if (count !== null && (count > expected.max || (exact && count < expected.min))) {
      handle.progress(count > expected.max ? 'Too many people: drawing it once more' : 'Someone is missing: drawing it once more')
      const again = await runPicture(ctx, itemId, 'seed' in job ? { ...job, seed: (job.seed + 7919) % 2 ** 31 } as PictureJob : job, handle)
      const recount = await peopleIn(ctx, sessionId, itemId, again.png, handle)
      made = again
      count = recount
      if (recount !== null) counts.push(recount)
    }
    await keepPicture(ctx, sessionId, itemId, made, used, count === null ? undefined : peopleCheckOf(expected, count, counts, deps.now(), exact))
  }

/** The generate job's steps, VAE, passes, sampling and negative from a choice or work (what is unset stays the engine's own). */
  const generateTuning = (from: Tuning): Partial<GenerateJob> => {
    const set = tuningOf(from)
    return { ...set.steps != null ? { steps: set.steps } : {}, ...set.vae != null ? { vae: set.vae } : {}, ...set.refine ? { refine: set.refine } : {}, ...set.face ? { face: set.face } : {}, ...set.sampler ? { sampler: set.sampler } : {}, ...set.scheduler ? { scheduler: set.scheduler } : {}, ...set.cfg != null ? { cfg: set.cfg } : {}, ...set.negative ? { negative: set.negative } : {} }
  }

  function startDraw(ctx: Ctx, sessionId: string, asked: DrawWork): void {
    const piece = safely(asked)
    track(ctx, sessionId, piece.item, piece.mode === 'edit' ? 'edit' : 'generate', 'Waiting for the pictures before it', async (handle) => {
      const { store } = ctx
      await store.updateItem(sessionId, piece.item, (item) => ({ ...item, state: 'running', error: null }))
      const [session, item] = await Promise.all([store.session(sessionId), store.item(sessionId, piece.item)])
      if (!session || !item) throw new Error('This session no longer exists.')
      if (piece.mode === 'edit') {
        if (!piece.source) throw new Error('An edit of a drawing needs the drawing to change.')
        const { job, used } = await editOf(ctx, sessionId, piece.source, piece.references, piece.prompt, piece.seed, null, { loras: piece.loras, engine: piece.engine, model: piece.model, textEncoder: piece.textEncoder, tuning: piece, safe: piece.safe })
        if (piece.expected) await makeCountedFrame(ctx, sessionId, piece.item, job, used, handle, piece.expected, true)
        else await makePicture(ctx, sessionId, piece.item, job, used, handle)
        return
      }
      const kind = session.entities.find((entity) => entity.id === item.for.entity)?.kind ?? 'object'
      const used: { item: ScriptsItem; as: string }[] = []
      // the work names what it runs on (the service resolved the drawing or bare job's setup, the adult LoRAs after its own)
      const engine = piece.engine ?? session.settings.imageEngine
      const textEncoder = piece.textEncoder ?? null
      const job: GenerateJob = {
        op: 'generate', engine, model: piece.model ?? null, loras: (piece.loras ?? []).map((lora) => ({ kind: 'base' as const, name: lora.name, strength: lora.strength })), prompt: piece.prompt, seed: piece.seed,
        aspect: DRAW_ASPECT[kind], shape: session.settings.canvas, ...textEncoder ? { textEncoder } : {}, ...generateTuning(piece),
      }
      if (piece.expected) await makeCountedFrame(ctx, sessionId, piece.item, job, used, handle, piece.expected, true)
      else await makePicture(ctx, sessionId, piece.item, job, used, handle)
    }, endItem(ctx, sessionId, piece.item, 'draw'))
  }

  function startFrame(ctx: Ctx, sessionId: string, asked: FrameWork): void {
    const piece = safely(asked)
    track(ctx, sessionId, piece.item, piece.base ? 'edit' : 'generate', 'Waiting for the pictures before it', async (handle) => {
      const { store } = ctx
      await store.updateItem(sessionId, piece.item, (item) => ({ ...item, state: 'running', error: null }))
      const session = await store.session(sessionId)
      if (!session) throw new Error('This session no longer exists.')
      // the canvas's shape at the model's own size: the take fits it to the canvas, never stretched
      const { width, height } = session.settings.canvas
      const options = { reframe: piece.reframe, loras: piece.loras, engine: piece.engine, model: piece.model, textEncoder: piece.textEncoder, tuning: piece, safe: piece.safe }
      if (piece.base) {
        const { job, used } = await editOf(ctx, sessionId, piece.base, piece.references, piece.instruction, piece.seed, `${width}:${height}`, options)
        if (piece.expected) await makeCountedFrame(ctx, sessionId, piece.item, job, used, handle, piece.expected)
        else await makePicture(ctx, sessionId, piece.item, job, used, handle)
        return
      }
      // nothing drawn to start from: the frame is drawn from the instruction on the editing job (scene drawings are its)
      const chosen = piece.engine ? { engine: piece.engine, model: piece.model ?? null, loras: [], textEncoder: piece.textEncoder ?? null, ...tuningOf(piece) } : await jobChoice(session, 'edit')
      const choice = piece.safe ? { ...chosen, loras: [], textEncoder: null } : chosen
      const job: GenerateJob = {
        op: 'generate', engine: choice.engine, model: choice.model,
        loras: [...choice.loras, ...(piece.loras ?? []).filter((lora) => !choice.loras.some((other) => other.name === lora.name))].map((lora) => ({ kind: 'base' as const, name: lora.name, strength: lora.strength })), prompt: piece.instruction,
        seed: piece.seed, shape: session.settings.canvas, ...choice.textEncoder ? { textEncoder: choice.textEncoder } : {}, ...generateTuning(piece.engine ? piece : choice),
      }
      if (piece.expected) await makeCountedFrame(ctx, sessionId, piece.item, job, [], handle, piece.expected)
      else await makePicture(ctx, sessionId, piece.item, job, [], handle)
    }, endItem(ctx, sessionId, piece.item, `${piece.role} frame`))
  }

  // ---- takes ----------------------------------------------------------------------------------

  /** Runs one media job on bytes and reads the named outputs; the job's scratch files are cleaned up. */
  async function mediaJob(ctx: Ctx, handle: Handle, step: string, spec: MediaJobSpec, inputs: MediaInput[], outputs: string[] = []): Promise<{ probe?: MediaProbe; files: Uint8Array[] }> {
    const jobId = `scripts-${step}-${uuidv7()}`
    try {
      const result = await deps.media.run(spec, inputs, {
        workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal: handle.signal,
        onProgress: (value) => handle.progress(value.stage, { value: value.value, max: value.max }),
      })
      const files: Uint8Array[] = []
      for (const name of outputs.length ? outputs : result.outputs.map((item) => item.name)) files.push(new Uint8Array(await new Response(await deps.media.download(jobId, name)).arrayBuffer()))
      return { probe: result.probe, files }
    } finally {
      await deps.media.cleanup(jobId)
    }
  }

  /** A continuation's AV latent: the side file of the take it continues, when that take saved one at this shape. Null: the clip is sent instead. */
  async function latentOf(ctx: Ctx, sessionId: string, key: string, items: readonly ScriptsItem[], size: { width: number; height: number }): Promise<Uint8Array | null> {
    const item = items.find((entry) => entry.id === (key.endsWith(LATENT_SUFFIX) ? key.slice(0, -LATENT_SUFFIX.length) : key))
    if (!item?.media || item.media.width !== size.width || item.media.height !== size.height) return null
    return await ctx.store.readItemSide(sessionId, item.id, item.rev, LATENT_SIDE)
  }

  /**
   * Every file a compiled shot names, read from the pool: an item's file, or a take's last frame for a key `<item>#end`. The pictures the node
   * reads at the canvas's exact shape (a first or last frame, a guide) are fitted to it by cover; a voice reference longer than its head is
   * sent as its head. The layout control video is the workflow's own (made from its track): nothing is read for it.
   */
  async function shotFiles(
    ctx: Ctx, sessionId: string, compiled: { files: Record<string, string> }, spec: { width: number; height: number; audios: readonly { use: string }[]; continueFrom?: { frames: number; sound: boolean } | null },
    items: readonly ScriptsItem[], handle: Handle, jobId: string,
  ): Promise<{ files: Record<string, string>; media: Record<string, H3Media> }> {
    const byId = new Map(items.map((item) => [item.id, item]))
    const files: Record<string, string> = { ...compiled.files }
    const sent: Record<string, H3Media> = {}
    const hooks = (step: string) => ({ workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal: handle.signal, step, service: deps.media })
    // a continuation sends its take's AV latent when there is one at this shape, in place of the clip it would re-encode
    const latentKey = files.continue_latent
    if (latentKey) {
      const latent = await latentOf(ctx, sessionId, latentKey, items, spec)
      if (latent) {
        sent[latentKey] = { bytes: latent, name: 'continue_latent.safetensors', type: 'application/octet-stream' }
        delete files.continue_clip
      } else delete files.continue_latent
    }
    for (const [parameter, key] of Object.entries(files)) {
      if (key === BLOCKING_LAYOUT || parameter === 'continue_latent') continue
      const end = key.endsWith(END_SUFFIX)
      const item = byId.get(end ? key.slice(0, -END_SUFFIX.length) : key)
      const bytes = !item?.media ? null : end ? await ctx.store.readItemSide(sessionId, item.id, item.rev, END_SIDE) : await ctx.store.readItemMedia(sessionId, item.id)
      if (!item?.media || !bytes) throw new Error(`"${item ? item.label : 'An input of this shot'}" has no ${end ? 'last frame' : 'file'} in the workspace.`)
      const source = { bytes, name: `${parameter}.${end ? 'png' : item.media.ext}`, type: end ? 'image/png' : item.media.contentType }
      const audioAt = /^ref_audio_(\d+)$/.exec(parameter)
      const voice = audioAt ? spec.audios[Number(audioAt[1]) - 1] : undefined
      if (parameter === 'continue_clip' && spec.continueFrom) {
        handle.progress('Cutting the clip to continue')
        const cut = await referenceTail(source, { frames: spec.continueFrom.frames, scale: 1, audio: spec.continueFrom.sound }, hooks('continue'))
        files[parameter] = `${key}#continue`
        sent[files[parameter]!] = { bytes: cut, name: 'continue.mp4', type: 'video/mp4' }
      } else if (voice?.use === 'voice' && (item.media.seconds ?? Infinity) > REFERENCE_VOICE_SECONDS) {
        handle.progress('Cutting the voice reference')
        const head = await referenceVoice(source, { seconds: REFERENCE_VOICE_SECONDS }, hooks(`voice-${audioAt![1]}`))
        files[parameter] = `${key}#${parameter}`
        sent[files[parameter]!] = { bytes: head, name: `${parameter}.wav`, type: 'audio/wav' }
      } else if (FITTED.test(parameter)) {
        files[parameter] = `${key}#${parameter}`
        sent[files[parameter]!] = { bytes: fitToCanvas(bytes, spec, 'cover'), name: `${parameter}.png`, type: 'image/png' }
      } else sent[key] ??= source
    }
    return { files, media: sent }
  }

  /**
   * The poster, the middle and last frames of a saved take, cut by the media service from the video, and its contact sheet when the
   * script checks its work (`sheet`: Bit looks at it before he judges the take).
   */
  async function takeSides(ctx: Ctx, sessionId: string, itemId: string, rev: number, video: Uint8Array, facts: { frames: number; fps: number; width: number; height: number }, handle: Handle, sheet: boolean): Promise<Uint8Array> {
    handle.progress('Cutting the poster and the last frame')
    // the start of the last frame, rounded down to the media service's milliseconds: a seek gives the first frame at or after its time
    const last = Math.floor((Math.max(0, facts.frames - 1) / facts.fps) * 1000) / 1000
    const input = (): MediaInput => ({ name: 'take.mp4', bytes: video })
    const poster = await mediaJob(ctx, handle, 'poster', { op: 'thumbnail', input: 'take.mp4', at: 0, size: { width: facts.width, height: facts.height }, output: 'poster.jpg' }, [input()], ['poster.jpg'])
    const end = await mediaJob(ctx, handle, 'end', { op: 'frames', input: 'take.mp4', at: [last], output: 'end' }, [input()], [])
    const middleAt = Math.floor(Math.floor((facts.frames - 1) / 2) / facts.fps * 1000) / 1000
    const middle = await mediaJob(ctx, handle, 'middle', { op: 'frames', input: 'take.mp4', at: [middleAt], output: 'middle' }, [input()], [])
    const png = end.files[0]
    const middlePng = middle.files[0]
    if (!poster.files[0]?.length) throw new Error('The media service did not return the poster.')
    if (!png || !isCompletePng(png)) throw new Error('The media service did not return the last frame.')
    if (!middlePng || !isCompletePng(middlePng)) throw new Error('The media service did not return the middle frame.')
    await ctx.store.saveItemSide(sessionId, itemId, rev, 'poster.jpg', poster.files[0])
    await ctx.store.saveItemSide(sessionId, itemId, rev, 'middle.png', middlePng)
    await ctx.store.saveItemSide(sessionId, itemId, rev, 'end.png', png)
    if (!sheet) return png
    // the whole take on one contact sheet (nine time-stamped frames, first to last) for the self-check: what happens between the ends
    // (clothes back on, a second copy of someone, a cut) shows only there; a sheet that fails leaves the take as it is
    try {
      handle.progress('Cutting the contact sheet')
      const at = Array.from({ length: 9 }, (_, index) => Math.floor(last * index / 8 * 1000) / 1000)
      const sheet = await mediaJob(ctx, handle, 'sheet', { op: 'frames', input: 'take.mp4', at, size: { width: 480, height: 480 }, sheet: { columns: 3, label: true }, output: 'sheet' }, [input()], [])
      const sheetPng = sheet.files[0]
      if (sheetPng && isCompletePng(sheetPng)) await ctx.store.saveItemSide(sessionId, itemId, rev, 'sheet.png', sheetPng)
    } catch (error) {
      if (aborted(error, handle.signal)) throw error
      console.warn(`The contact sheet of take ${itemId} was skipped: ${error instanceof Error ? error.message : String(error)}`)
    }
    return png
  }

  /** The rules check of a saved take: the people vision finds in it against what the shot's framing can show. It never fails the take (any error leaves `check` null). */
  async function checkTake(ctx: Ctx, sessionId: string, take: RenderWork, session: Pick<ScriptsSession, 'entities'>, derived: DerivedShot, bytes: Uint8Array, jobId: string, handle: Handle): Promise<void> {
    if (!deps.track) return
    try {
      handle.progress('Checking the take')
      // Read enough frames to catch a body swap or a second copy, but keep a 13 s take to about 16 readings of the CPU vision service.
      const fps = Math.min(2, Math.max(0.75, 16 / Math.max(1, derived.shot.seconds)))
      const track = await deps.track(bytes, { workspaceId: ctx.workspaceId, jobId: `${jobId}:check`, signal: handle.signal, clipFps: 24, fps })
      const frames = track.map((frame) => ({ at: frame.at, people: frame.vision?.state === 'ready' ? frame.vision.result.people.length : null, luminance: frame.luminance }))
      const expected = expectationsOf(session, derived.states.start, derived.states.end, derived.shot.camera.framing)
      const check = takeCheck(expected, frames, deps.now())
      await ctx.store.updateItem(sessionId, take.item, (item) => ({ ...item, check }))
    } catch (error) {
      if (aborted(error, handle.signal)) throw error
      console.warn(`The rules check of take ${take.item} was skipped: ${error instanceof Error ? error.message : String(error)}`)
    }
  }

  /** One take, on the video lane: derived from the script as it is now, run, and saved (a re-run of a take that has a file saves a new revision). */
  async function renderNow(ctx: Ctx, sessionId: string, take: RenderWork, handle: Handle): Promise<void> {
    const { store } = ctx
    const [session, items, catalog] = await Promise.all([store.session(sessionId), store.items(sessionId), deps.catalog()])
    if (!session) throw new Error('This session no longer exists.')
    if (!session.shots.some((shot) => shot.id === take.shot)) throw new Error('The shot of this take no longer exists.')
    const current = items.find((item) => item.id === take.item)
    if (!current) throw new Error('This take was deleted.')
    const adult = await deps.nsfwAllowed?.().catch(() => false) === true
    const derived = deps.derive(session, items, take.shot, undefined, { adult })
    if (!derived.ready) throw new Error(refusal(derived))
    await store.updateItem(sessionId, take.item, (item) => ({ ...item, state: 'running', error: null }))
    handle.progress('Planning the shot')
    let spec = deps.specOf(derived, session)
    // a continued shot reads the take before's AV latent when that take saved one at this shape (its clip is the fallback)
    if (spec.continueFrom && spec.continueFrom.latent === undefined) {
      const previous = items.find((item) => item.id === spec.continueFrom!.key)
      const saved = previous ? await latentOf(ctx, sessionId, previous.id, items, spec) : null
      if (saved) spec = { ...spec, continueFrom: { ...spec.continueFrom, latent: latentKeyOf(spec.continueFrom.key) } }
    }
    const engine = engineRegistry(catalog).videoDeclaration(H3_ENGINE)
    const blockingTrack = spec.layout && derived.blocking.entities.length ? layoutTrack(derived.blocking, spec.frames, { width: spec.width, height: spec.height }) : null
    // the script's LoRAs and the shot's own (with the script's adult ones on anyone bare while the workspace allows it), after
    // the preset's; and none the workspace's NSFW setting hides
    const shown = [...new Set([...Object.values(derived.states.start), ...Object.values(derived.states.end)].filter((state) => state.present).map((state) => state.entity))]
    // a take showing anyone not stated to be an adult runs on the preset's own checkpoint with none of the script's or the shot's LoRAs
    const standard = needsStandardTools(session, shown)
    // a strength of null follows the LoRA's page, resolved here from the catalog
    const script = standard ? [] : await resolveH3Loras(session.settings.video?.loras ?? [])
    const own = standard ? [] : withoutHidden([...script, ...derived.loras.video.filter((lora) => !script.some((other) => other.name === lora.name)).map(({ name, strength }) => ({ name, strength }))], await hiddenNow())
    // the anti-burn LoRA rides every continued take, unless the preset's or the script's/shot's LoRAs already hold it
    const presetLoras = enginePresets(engine).find((item) => item.id === session.settings.preset)?.[spec.task].loras ?? []
    const loras = spec.continueFrom && ![...presetLoras, ...own].some((lora) => lora.name === ANTI_BURN.name) ? [...own, ANTI_BURN] : own
    // the take's latent is saved when the next shot of its scene continues from it
    const at = session.shots.findIndex((shot) => shot.id === take.shot)
    const following = at >= 0 ? session.shots[at + 1] : undefined
    const saveLatent = !!following && following.scene === session.shots[at]!.scene && continuesOf(session, following, session.shots[at]!)
    const plan = deps.plan({
      spec, engine, preset: session.settings.preset, seed: take.seed, media: mediaLookup(items),
      // the script's own checkpoint for this task, over the preset's
      ...videoChoice(session.settings.video && !standard ? { ...session.settings.video, loras: script } : undefined, spec.task),
      loras, ...saveLatent ? { saveLatent } : {},
      names: (key) => items.find((item) => item.id === key.replace(END_SUFFIX, ''))?.label ?? null,
      ...blockingTrack ? { layout: { track: JSON.stringify(blockingTrack) } } : {},
    })
    if (plan.compiled.problems.length) throw new Error(`Shot ${derived.number} cannot render: ${plan.compiled.problems.join(' ')}`)
    // a fresh job id per run: Conductor answers a job id it has seen with that job, so a rebuilt take would get its first clip back
    const jobId = `scripts:take:${take.item}:${uuidv7()}`
    handle.progress('Reading the inputs')
    const { files, media: inputs } = await shotFiles(ctx, sessionId, plan.compiled, plan.spec, items, handle, jobId)
    handle.signal.throwIfAborted()
    const timer = createStageTimer()
    // the sound pass: auto when the take used any LoRA beyond the preset's own (turbo and concept LoRAs make the hum)
    const soundSet = session.settings.video?.sound ?? { pass: 'auto' as const, steps: 8, denoise: 0.7 }
    const soundOn = soundSet.pass === 'on' || (soundSet.pass === 'auto' && own.length > 0)
    const result = await deps.runShot(
      { ...plan.compiled, files }, inputs,
      {
        workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal: handle.signal, progress: handle.progress, preview: handle.preview, timer,
        sound: { pass: soundOn ? 'on' : 'off', steps: soundSet.steps, denoise: soundSet.denoise },
      },
    )
    timer.end()
    handle.signal.throwIfAborted()
    handle.progress('Saving the take')
    const used = [...new Set(specInputs(plan.spec).map((input) => input.key.replace(END_SUFFIX, '')))].flatMap((id) => items.find((item) => item.id === id) ?? [])
    const compiledParams = plan.compiled.params as Record<string, unknown>
    const continued = derived.continuation ?? null
    const recipe = plainJson({
      kind: 'take', shot: take.shot, by: current.recipe?.by ?? null, preset: plan.preset.id, seed: take.seed, prompt: plan.compiled.prompt, models: shotModels(plan.sampling, plan.compiled.params),
      loras: plan.sampling.loras.map(({ name, strength }) => ({ name, strength })), timings: timer.timings(),
      ...result.sound ? { sound: result.sound.ran ? { ran: true, steps: soundSet.steps, denoise: soundSet.denoise } : { ran: false, error: result.sound.error ?? null } } : {},
      // what a finishing run of the take (its sound or faces redone) runs with again
      compiled: { params: Object.fromEntries(['shift_video', 'shift_audio', 'attention'].flatMap((key) => compiledParams[key] === undefined ? [] : [[key, compiledParams[key]]])) },
      // the take this one carries on from and the frames it repeats, which the stitcher trims
      ...continued ? { continued: { take: continued.take, rev: continued.rev, frames: continued.frames } } : {},
    })
    // the record and the derivation key first (the item is still running), then the file, which makes it ready
    const inputList = specInputs(plan.spec).flatMap(({ key, as }) => {
      const source = items.find((entry) => entry.id === key.replace(END_SUFFIX, '').replace(LATENT_SUFFIX, ''))
      return source ? [{ item: source.id, rev: source.rev, as }] : []
    })
    if (continued && !inputList.some((input) => input.as === 'continue')) inputList.push({ item: continued.take, rev: continued.rev, as: 'continue' })
    await store.updateItem(sessionId, take.item, (item) => ({ ...item, recipe, key: derived.key, inputs: inputList }))
    const facts = { type: 'video' as const, ext: 'mp4', contentType: 'video/mp4', width: plan.spec.width, height: plan.spec.height, frames: result.frames, fps: 24, seconds: result.seconds, hasAudio: true }
    const saved = await store.saveItemMedia(sessionId, take.item, result.bytes, facts, current.media ? { newRev: true } : undefined)
    await journal(ctx, sessionId, 'item.ready', take.item, { op: 'render', shot: take.shot, preset: plan.preset.id, inputs: used.length }, `take made (seed ${take.seed})`)
    // the contact sheet and the vision count only when the script checks its work
    const checks = session.settings.checks === true
    const endPng = await takeSides(ctx, sessionId, take.item, saved.rev, result.bytes, { frames: result.frames, fps: 24, width: facts.width, height: facts.height }, handle, checks)
    // the take's last frame is counted, always: more people than the shot ends with (a duplicate) has the drive render it once more
    const ending = expectationsOf(session, derived.states.end, derived.states.end, derived.shot.camera.framing)
    const endCount = await peopleIn(ctx, sessionId, take.item, endPng, handle)
    if (endCount !== null) await store.updateItem(sessionId, take.item, (item) => ({ ...item, check: peopleCheckOf(ending, endCount, [endCount], deps.now()) }))
    if (result.latent?.length) await store.saveItemSide(sessionId, take.item, saved.rev, LATENT_SIDE, result.latent)
    if (checks) await checkTake(ctx, sessionId, take, session, derived, result.bytes, jobId, handle)
    // one take at a time: the newest finished take is the shot's take (the user can choose an older one), so the next shot continues from it
    await store.update(sessionId, (current) => {
      const shot = current.shots.find((one) => one.id === take.shot)
      return shot && shot.chosenTake !== take.item ? applyChange(current, { type: 'shot.choose', id: shot.id, take: take.item }, { now: deps.now(), id: uuidv7 }) : current
    }).catch(() => undefined)
  }

  function startRender(ctx: Ctx, sessionId: string, take: RenderWork): void {
    // the place in the line is taken first, so takes start in the order they were queued
    const ticket = enterLine(ctx.workspaceId)
    try {
      track(ctx, sessionId, take.item, 'generate', 'Waiting for another take to finish', async (handle) => {
        try {
          await ticket.turn(handle.signal, () => handle.progress('Waiting for another take to finish'))
          await renderNow(ctx, sessionId, take, handle)
        } finally {
          ticket.leave()
        }
      }, endItem(ctx, sessionId, take.item, 'render'))
    } catch (error) {
      ticket.leave()
      throw error
    }
  }

  // ---- stopping and following ---------------------------------------------------------------

  async function cancelById(id: string): Promise<boolean> {
    const tracked = work.get(id)
    if (!tracked?.job.running) return false
    tracked.controller.abort(new Error('Cancelled.'))
    await tracked.finished
    return true
  }

  return {
    async draw(store, sessionId, pieces, actor) {
      const ctx = contextOf(store, actor)
      for (const piece of pieces) startDraw(ctx, sessionId, piece)
    },

    async frame(store, sessionId, pieces, actor) {
      const ctx = contextOf(store, actor)
      for (const piece of pieces) startFrame(ctx, sessionId, piece)
    },

    async render(store, sessionId, takes, actor) {
      const ctx = contextOf(store, actor)
      for (const take of takes) startRender(ctx, sessionId, take)
    },

    list(): ImageJob[] {
      const now = deps.now()
      return [...work.values()].map((item) => structuredClone(item.job)).filter((job) => job.running || (job.finishedAt !== null && now - job.finishedAt < deps.keepMs))
    },

    running,
    whenDone: (itemId) => work.get(itemId)?.finished ?? Promise.resolve(),

    async cancel(itemId) {
      await cancelById(itemId)
    },

    async cancelSession(sessionId) {
      const ids = [...work.values()].filter((item) => item.sessionId === sessionId && item.job.running).map((item) => item.job.ownerId)
      await Promise.all(ids.map(cancelById))
    },

    async cancelAll(reason = 'The workspace closed.', workspaceId) {
      const stopped = [...work.values()].filter((item) => item.job.running && (workspaceId === undefined || item.workspaceId === workspaceId))
      for (const item of stopped) item.controller.abort(new Error(reason))
      await Promise.all(stopped.map((item) => item.finished))
    },
  }
}

// Work keeps running when the user opens another workspace: it holds its own store and workspace id.
export const scriptsJobs: ScriptsJobs = createScriptsJobs(
  {
    policies: readPolicies, catalog: readCatalog,
    workspaceId: () => {
      const active = activeWorkspace()
      if (!active) throw new Error('No workspace is open.')
      return active.storeId
    },
    announce: (workspaceId, job) => { publish(`workspace:${workspaceId}`, 'image.run', job) },
    announcePreview: (workspaceId, preview) => { publish(`workspace:${workspaceId}`, 'run.preview', preview) },
    now: Date.now, keepMs: 60_000,
    pictures: createPictureRunner(defaultPictureDeps(processSingleton('scripts.imageRuns', () => new Map()))),
    derive: deriveShot, specOf, plan: planShot, runShot: runH3Spec, media, track: trackTake, pictureSlots: 4,
    countPeople: async (png, signal) => (await (await import('~/server/vision')).analyzePicture(png, { signal })).people.length,
    nsfwAllowed: async () => (await (await import('~/server/models-policy/policy')).modelPolicy()).nsfwAllowed,
    hiddenModels: async () => await (await import('~/server/models-policy/enforce')).hiddenModelNames(),
  },
  processSingleton('scripts.work', () => new Map<string, Tracked>()),
  processSingleton('scripts.line', () => new Map<string, Ticket[]>()),
  processSingleton('scripts.slots', () => new Map<string, { running: number; waiting: (() => void)[] }>()),
)
