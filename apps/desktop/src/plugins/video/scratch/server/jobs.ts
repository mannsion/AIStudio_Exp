import { recipeOf, recipeVideo } from '../domain/recipes'
import { uuidv7 } from '~/lib/ids'
import type { JudgeRecord } from '~/lib/pictures/types'
import type { ImageJob } from '~/lib/image-runs/types'
import { type ActiveImageInference, autoSize, inferenceProblem, type ImageInferenceConfig, resolveImageSize, sizeAtModelScale } from '~/lib/image-inference/config'
import { type ImageControl, CONTROL_DEFAULTS, type PoseJson } from '~/lib/image-inference/control'
import { withoutControlNotes } from '~/lib/image-inference/control-plan'
import { editsTakeReferences, planEdit, planGeneration } from '~/lib/image-inference/plan'
import { withoutRecipeNotes } from '~/lib/image-inference/recipe'
import type { AppPolicies } from '~/lib/policies/schema'
import { H3_CANVAS_ASPECTS, H3_FAST_EDGE, H3_FPS, h3Canvas, h3FitSize } from '~/lib/video/h3'
import type { H3PoseJson } from '~/lib/video/types'
import { currentAgentTurn } from '~/server/agents/turn-context'
import type { WorkflowValue } from '~/server/comfy/workflows'
import { publish } from '~/server/events/bus'
import { createImageRuns, defaultImageRunDeps, type ImageRunRegistry, type ImageRunRequest, type SavedImage } from '~/server/image-runs/runner'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { thumbnail } from '~/server/image-runs/thumbnail'
import { media, type MediaInput } from '~/server/media/client'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import type { runMusic } from '~/server/audio/music'
import type { H3Media, runH3Clip, runH3SoundPass } from '~/server/video/h3'
import { activeWorkspace, beforeWorkspaceChange } from '~/server/workspaces/session'
import type { MediaProbe } from '../../../../../../../infrastructure/media/contracts/api'
import { mediaData, mediaPictureRef } from '../contracts/storage'
import type { MediaFile, MediaItem, MediaKind, ScratchSession, ScratchTake } from '../contracts/types'
import { type CheckpointFacts, clipKeys, plannedClip, takeOfKey, tuningOf } from '../domain/clip'
import { chosenTake, rowDraft, rowProblems, stitchPlan, testRenderParts } from '../domain/rows'
import { takeBusy } from '../domain/view'
import type { RenderInput, ScratchJobs, ScratchPictureSetup, ScratchStore } from './context'
import { checkpointFacts } from './options'
import { scratchStore } from './store'
import { analyzePicture, queueVision } from '~/server/vision'
import { madePicture } from '~/lib/pictures/carry'
import type { StoredPicture } from '~/lib/pictures/types'

/**
 * Scratch's live work. A take is one MiniMax H3 run (`runH3Clip`, src/server/video/h3.ts) on the video lane: every take of a
 * Render is queued at once and they run in order (each waits for the one before it; the engine would queue them anyway, this
 * keeps the order and says so). A picture or an edit is one ComfyUI image run through the shared image runs, its own media
 * record; frames, clips and posters go through the media service. All of it is owned by the workspace it started in (the store,
 * policies and workspace id are captured with the request), cancellable, and shown as `image.run` events whose ownerId is the
 * take or the media item. A take that fails or is cancelled keeps its record (state and error), so the user sees what happened.
 */

const randomSeed = () => Math.floor(Math.random() * 2 ** 31)
const POSTER_BOX = 640
const SHEET_FRAMES = 8
const SHEET_TILE = 384
const PICTURE_THUMB = 512

export type ClipRunner = typeof runH3Clip
export type SoundRunner = typeof runH3SoundPass
export type SongRunner = typeof runMusic

export type ScratchJobDeps = {
  store: ScratchStore
  policies: () => Promise<AppPolicies>
  workspaceId: () => string
  /** The image engine for a look (model and LoRAs resolved against what is installed). */
  inference: (config: ImageInferenceConfig) => Promise<ActiveImageInference>
  /** Starts one image run (default: the shared image runner); tests replace it. */
  startRun?: (request: ImageRunRequest, context: { workspaceId: string; policies: AppPolicies }) => Promise<unknown>
  /** One H3 clip (default: the shared runner); tests replace it. */
  runClip?: ClipRunner
  /** The sound pass alone on a finished clip (default: the shared runner); tests replace it. */
  cleanClip?: SoundRunner
  /** One song (default: the shared music runner); tests replace it. */
  runSong?: SongRunner
  /** The installed H3 checkpoints and the modes' LoRA flags, read when a draft with a chosen checkpoint renders (default: the model library). */
  checkpoints?: () => Promise<CheckpointFacts>
  seed: () => number
  /** Describes a take's last frame (default: the picture judge, loaded when first needed); tests replace it. */
  judge?: (png: Uint8Array, options: { workspaceId: string; signal?: AbortSignal; purpose?: string }) => Promise<JudgeRecord>
  announce: (workspaceId: string, job: ImageJob) => void
  runs: typeof defaultImageRunDeps
  media?: typeof media
}

type Handle = { signal: AbortSignal; progress: (stage: string, progress?: { value: number; max: number } | null) => void }
type Tracked = { job: ImageJob; controller: AbortController; workspaceId: string; sessionId: string; finished: Promise<void>; byUser?: boolean }
/** How a job ended without finishing; `byUser`: the user stopped it (not a closing workspace or a restart). */
type Outcome = { status: 'failed' | 'cancelled'; error: string | null; byUser?: boolean }

/** How often a run's progress within one stage reaches the page. */
const ANNOUNCE_MS = 250

const describe = (error: unknown, policies: AppPolicies) => ((error instanceof Error ? error.message : String(error ?? '')).trim() || 'The run failed and the engine gave no reason.').slice(0, policies.validation.errorChars)
/** H3Test's closed-mouth frame: how far back from a take's end it looks (QUIET_SAMPLES frames, QUIET_STEP s apart), and how open a mouth may be and count as closed (the vision service's inner-lip gap over the mouth's width). */
const QUIET_SAMPLES = 13
const QUIET_STEP = 0.25
const QUIET_OPEN = 0.1

const aborted = (error: unknown, signal: AbortSignal) => signal.aborted || (error instanceof DOMException && error.name === 'AbortError')
const bytesOf = async (stream: ReadableStream<Uint8Array>) => new Uint8Array(await new Response(stream).arrayBuffer())
const lookConfig = (look: ScratchSession['pictures']): ImageInferenceConfig => ({
  // a strength of null follows the LoRA's page (resolved with the catalog); the session upgraded its old 1s itself
  engine: look.engine, model: look.model ?? '', loras: look.loras.map((lora) => ({ kind: 'base' as const, name: lora.name, strength: lora.strength })), loraStrengthFollows: true,
  vae: '', clipSkip: null, steps: look.steps, refine: look.refine ?? null, face: look.face ?? null, edit: { use: 'generation' },
  sampler: look.sampler ?? null, scheduler: look.scheduler ?? null, cfg: look.cfg ?? null, negative: look.negative ?? null,
})

/**
 * The size a picture of the session is drawn at: the shape asked for (default the clip's) exactly, at the model's own size
 * (Qwen-Image: the clip's 1344×768 as 2688×1536), so H3 takes the picture as it is; the size picked in /config (H3's canvas of the
 * shape times 1, 1.5 or 2) first when the model can draw it; the model's nearest listed size only when it cannot draw the shape
 * exactly; an exact size when asked for.
 */
function pictureSize(session: ScratchSession, inference: ActiveImageInference, input: { aspect?: string; width?: number; height?: number }, policies: AppPolicies): { width: number; height: number } {
  const look = session.pictures
  const label = inference.model.title ?? inference.model.name ?? inference.definition.label
  const explicit = input.width && input.height
  const aspect = input.aspect ?? `${session.video.size.width}:${session.video.size.height}`
  // a named H3 aspect ("16:9") is H3's own canvas of it (1344×768), other ratios as written
  const named = H3_CANVAS_ASPECTS.find((item) => item === input.aspect)
  const [across, down] = aspect.split(':').map(Number)
  const shape = named ? h3Canvas(named, null, session.video.edge === 'fast' ? H3_FAST_EDGE : null) : input.aspect ? { width: across!, height: down! } : session.video.size
  const exact = inference.sizes && shape.width > 0 && shape.height > 0 ? sizeAtModelScale(shape, inference.sizes) : null
  // a named aspect's canvas and the clip's are one; a bare ratio gets the largest H3 allows
  const canvas = named || !input.aspect ? shape : h3FitSize({ width: across! * 1024, height: down! * 1024 })
  const drawable = (wanted: { width: number; height: number }) => {
    try {
      return resolveImageSize(wanted, null, inference.sizes, policies.images.dimensions, label)
    } catch {
      return null
    }
  }
  const picked = look.scale && canvas.width > 0 && canvas.height > 0 ? drawable({ width: canvas.width * look.scale, height: canvas.height * look.scale }) : null
  return explicit
    ? resolveImageSize({ width: input.width!, height: input.height! }, null, inference.sizes, policies.images.dimensions, label)
    : picked ?? exact ?? autoSize(inference.sizes, aspect, label)
}

const TYPES: Record<string, { ext: string; type: string }> = {
  'image/png': { ext: 'png', type: 'image/png' }, 'image/jpeg': { ext: 'jpg', type: 'image/jpeg' }, 'image/webp': { ext: 'webp', type: 'image/webp' },
  'video/mp4': { ext: 'mp4', type: 'video/mp4' }, 'video/webm': { ext: 'webm', type: 'video/webm' }, 'video/quicktime': { ext: 'mov', type: 'video/quicktime' },
  'audio/wav': { ext: 'wav', type: 'audio/wav' }, 'audio/x-wav': { ext: 'wav', type: 'audio/wav' }, 'audio/mpeg': { ext: 'mp3', type: 'audio/mpeg' }, 'audio/mp3': { ext: 'mp3', type: 'audio/mpeg' },
  'audio/flac': { ext: 'flac', type: 'audio/flac' }, 'audio/ogg': { ext: 'ogg', type: 'audio/ogg' }, 'audio/mp4': { ext: 'm4a', type: 'audio/mp4' }, 'audio/x-m4a': { ext: 'm4a', type: 'audio/mp4' },
}
const BY_EXTENSION: Record<string, string> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', mp4: 'video/mp4', m4v: 'video/mp4', webm: 'video/webm', mov: 'video/quicktime',
  wav: 'audio/wav', mp3: 'audio/mpeg', flac: 'audio/flac', ogg: 'audio/ogg', oga: 'audio/ogg', m4a: 'audio/mp4',
}

/** What an uploaded file is: its stored extension and type and the media kind, from its type else its name; null when Scratch takes no such file. */
export function classifyUpload(name: string, type: string): { kind: MediaKind; ext: string; type: string } | null {
  const mime = type.split(';')[0]!.trim().toLowerCase()
  const known = TYPES[mime] ?? TYPES[BY_EXTENSION[name.split('.').at(-1)?.toLowerCase() ?? ''] ?? '']
  if (!known) return null
  const kind: MediaKind = known.type.startsWith('image/') ? 'picture' : known.type.startsWith('video/') ? 'video' : 'audio'
  return { ...known, kind }
}

export function createScratchJobs(deps: ScratchJobDeps, work: Map<string, Tracked> = new Map(), registry: ImageRunRegistry = new Map(), lanes: Map<string, Promise<void>> = new Map()) {
  const mediaService = deps.media ?? media
  /** Which session each live image run belongs to (the run registry knows only owners). */
  const sessionOf = new Map<string, string>()
  let keepMs = 60_000

  /** Everything a request needs to outlive itself: the workspace's store, id and accepted policies. */
  async function context() {
    // workspaceId() throws when no workspace is open
    const [policies, workspaceId] = await Promise.all([deps.policies(), Promise.resolve(deps.workspaceId())])
    keepMs = policies.video.scratch.keepFinishedMs
    return { store: deps.store.capture(), policies, workspaceId }
  }
  type Context = Awaited<ReturnType<typeof context>>
  const idle = () => createImageRuns(deps.runs, registry)
  const running = (id: string) => Boolean(work.get(id)?.job.running || idle().running(id))

  /** Runs `body` as a tracked job of `targetId`; `end` records a failure or a cancel on the item's document. */
  function track(ctx: Context, sessionId: string, targetId: string, label: string, body: (handle: Handle) => Promise<void>, end: (outcome: Outcome) => Promise<void>): Tracked {
    if (running(targetId)) throw new Error('This is already being made. Wait for it or stop it first.')
    const controller = new AbortController()
    const job: ImageJob = {
      id: crypto.randomUUID(), ownerId: targetId, outputId: targetId, kind: 'generate', phase: 'queued', running: true, stage: label, progress: null,
      startedAt: Date.now(), finishedAt: null, error: null, retryable: undefined,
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
        const moved = job.phase !== 'running' || job.stage !== stage
        job.phase = 'running'
        job.stage = stage
        job.progress = progress && progress.max > 0 ? progress : null
        announce(moved)
      },
    }
    work.set(targetId, tracked)
    announce()
    tracked.finished = (async () => {
      try {
        await body(handle)
        job.phase = 'complete'
        job.stage = 'Done'
      } catch (error) {
        const cancelled = aborted(error, controller.signal)
        job.phase = cancelled ? 'cancelled' : 'error'
        job.stage = cancelled ? 'Cancelled' : 'Failed'
        job.error = cancelled ? null : describe(error, ctx.policies)
        await end({ status: cancelled ? 'cancelled' : 'failed', error: job.error, ...cancelled && tracked.byUser ? { byUser: true } : {} }).catch(() => {})
      } finally {
        job.running = false
        job.progress = null
        job.finishedAt = Date.now()
        announce()
        setTimeout(() => { if (work.get(targetId) === tracked) work.delete(targetId) }, ctx.policies.video.scratch.keepFinishedMs)
      }
    })()
    return tracked
  }

  /** Takes of one workspace run one after another, in the order they were queued; a cancelled one lets the next go. */
  async function inLine<T>(workspaceId: string, signal: AbortSignal, waiting: () => void, body: () => Promise<T>): Promise<T> {
    const previous = lanes.get(workspaceId) ?? Promise.resolve()
    let release!: () => void
    const gate = new Promise<void>((resolve) => { release = resolve })
    const tail = previous.then(() => gate)
    lanes.set(workspaceId, tail)
    void tail.then(() => { if (lanes.get(workspaceId) === tail) lanes.delete(workspaceId) })
    try {
      waiting()
      await Promise.race([previous, new Promise<never>((_resolve, reject) => {
        if (signal.aborted) reject(signal.reason)
        signal.addEventListener('abort', () => reject(signal.reason), { once: true })
      })])
      signal.throwIfAborted()
      return await body()
    } finally {
      release()
    }
  }

  // ---- media service helpers ------------------------------------------------------------

  type MediaStep = { jobId: string; signal?: AbortSignal; progress?: Handle['progress'] }
  /** Runs one media job on `inputs`, reads the named outputs and cleans up. */
  async function mediaJob(ctx: Context, step: MediaStep, spec: Parameters<typeof media.run>[0], inputs: MediaInput[], outputs: string[] = []): Promise<{ probe?: MediaProbe; files: Uint8Array[]; names: string[] }> {
    try {
      const result = await mediaService.run(spec, inputs, {
        workspaceId: ctx.workspaceId, jobId: step.jobId, parentId: currentAgentTurn(), signal: step.signal,
        onProgress: step.progress ? (value) => step.progress!(value.stage, { value: value.value, max: value.max }) : undefined,
      })
      const names = outputs.length ? outputs : result.outputs.map((item) => item.name)
      const files: Uint8Array[] = []
      for (const name of names) files.push(await bytesOf(await mediaService.download(step.jobId, name)))
      return { probe: result.probe, files, names }
    } finally {
      await mediaService.cleanup(step.jobId)
    }
  }
  const mediaId = (what: string) => `video-${what}-${uuidv7()}`

  async function probeOf(ctx: Context, name: string, content: Uint8Array): Promise<MediaProbe> {
    const { probe } = await mediaJob(ctx, { jobId: mediaId('probe') }, { op: 'probe', input: name }, [{ name, bytes: content }])
    if (!probe) throw new Error('The media service could not read this file.')
    return probe
  }
  /** A JPEG poster of the first frame of a clip or video, the box `POSTER_BOX` wide at most; null if the media service cannot make one. */
  async function posterOf(ctx: Context, name: string, content: Uint8Array | ReadableStream<Uint8Array>, signal?: AbortSignal): Promise<Uint8Array | null> {
    try {
      const input: MediaInput = content instanceof Uint8Array ? { name, bytes: content } : { name, stream: content }
      const { files } = await mediaJob(ctx, { jobId: mediaId('poster'), signal }, { op: 'thumbnail', input: name, at: 0, size: { width: POSTER_BOX, height: POSTER_BOX }, output: 'poster.jpg' }, [input], ['poster.jpg'])
      return files[0] ?? null
    } catch (error) {
      if (signal?.aborted) throw error
      return null
    }
  }
  const pictureThumb = (png: Uint8Array): Uint8Array | null => {
    const made = thumbnail(png, PICTURE_THUMB, 80)
    return made?.type === 'image/jpeg' ? made.bytes : null
  }

  // ---- pictures -------------------------------------------------------------------------

  /** A finished picture saved into the bin (with its thumbnail). */
  async function savePicture(store: ScratchStore, sessionId: string, mediaItemId: string, png: Uint8Array): Promise<MediaItem> {
    if (!isCompletePng(png)) throw new Error('The picture is damaged.')
    const size = pngSize(png)
    const item = await store.saveMediaFile(sessionId, mediaItemId, png, { ext: 'png', type: 'image/png', width: size.width, height: size.height, seconds: null, audio: null })
    const thumb = pictureThumb(png)
    if (thumb) await store.saveMediaThumb(sessionId, mediaItemId, thumb).catch(() => {})
    return item
  }

  /** Where a bin picture's file is (savePicture always writes a PNG). */
  const pictureAt = (store: ScratchStore, sessionId: string, mediaItemId: string): SavedImage => ({ store: store.source, path: mediaData(sessionId, mediaItemId, 'png') })

  /** A run's record before it starts: failures keep the record with their reason, a cancel removes it. */
  const pictureEnd = (store: ScratchStore, sessionId: string, mediaItemId: string) => async (status: 'error' | 'cancelled', error: string | null) => {
    sessionOf.delete(mediaItemId)
    if (status === 'cancelled') await store.removeMedia(sessionId, mediaItemId)
    else await store.patchMedia(sessionId, mediaItemId, { state: 'failed', error: error ?? 'The run failed.' })
  }

  async function startRun(ctx: Context, request: ImageRunRequest) {
    if (deps.startRun) await deps.startRun(request, { workspaceId: ctx.workspaceId, policies: ctx.policies })
    else await createImageRuns({ ...deps.runs, workspaceId: () => ctx.workspaceId, policies: async () => ctx.policies }, registry).start(request)
  }

  async function makePicture(sessionId: string, input: Parameters<ScratchJobs['makePicture']>[1]): Promise<MediaItem[]> {
    const ctx = await context()
    const { store, policies } = ctx
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const count = Math.min(policies.video.scratch.picturesMax, Math.max(1, Math.round(input.count ?? 1)))
    const look = session.pictures
    const inference = await deps.inference(lookConfig(look))
    const problem = inferenceProblem(inference)
    if (problem) throw new Error(problem.reason)
    const size = pictureSize(session, inference, input, policies)
    const control: ImageControl | undefined = input.pose
      ? { type: 'pose', source: { kind: 'pose', pose: input.pose as PoseJson }, strength: CONTROL_DEFAULTS.strength, start: CONTROL_DEFAULTS.start, end: CONTROL_DEFAULTS.end }
      : undefined
    const made: MediaItem[] = []
    for (let index = 0; index < count; index++) {
      const seed = input.seed != null ? input.seed + index : deps.seed()
      // the agent's negative only where the setup sets none (the setup's own is the user's, in /config)
      const negative = !look.negative?.trim() && input.negative?.trim() ? input.negative.trim() : undefined
      const planned = planGeneration(inference, { prompt: input.prompt, width: size.width, height: size.height, seed, fallbackSteps: look.steps ?? undefined, control, bounds: policies.images.dimensions, ...negative ? { negative } : {} })
      const name = (input.label?.trim() || input.prompt.trim()).slice(0, policies.validation.labelChars - 3)
      const item = await store.createMedia(sessionId, {
        kind: 'picture', label: count > 1 ? `${name} ${index + 1}` : name, state: 'running', picture: madePicture({ by: 'generated' }, [], Date.now()),
        origin: { by: 'generate', prompt: planned.prompt, engine: look.engine, model: inference.model.name ?? null, loras: inference.loras.map(({ name, strength }) => ({ name, strength })), steps: look.steps, seed, pose: (input.pose as H3PoseJson | null | undefined) ?? null },
      })
      sessionOf.set(item.id, sessionId)
      try {
        await startRun(ctx, {
          ownerId: item.id, outputId: item.id, kind: 'generate',
          input: async () => ({ workflow: planned.workflow, parameters: withoutControlNotes(withoutRecipeNotes({ ...planned.parameters })) as Record<string, WorkflowValue> }),
          complete: async (png) => { await savePicture(store, sessionId, item.id, png); sessionOf.delete(item.id); return pictureAt(store, sessionId, item.id) },
          fail: pictureEnd(store, sessionId, item.id),
        })
        made.push(item)
      } catch (error) {
        sessionOf.delete(item.id)
        await store.removeMedia(sessionId, item.id).catch(() => {})
        if (!made.length) throw error
        break
      }
    }
    return made
  }

  /** The picture setup as it draws now: the engine resolved against what is installed and the size a picture comes out at, or why it cannot draw. */
  async function pictureSetup(sessionId: string): Promise<ScratchPictureSetup> {
    const ctx = await context()
    const session = await ctx.store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    let inference: ActiveImageInference
    try { inference = await deps.inference(lookConfig(session.pictures)) } catch (error) { return { inference: null, size: null, problem: describe(error, ctx.policies) } }
    const problem = inferenceProblem(inference)
    if (problem) return { inference, size: null, problem: problem.reason }
    let size: { width: number; height: number } | null = null
    try { size = pictureSize(session, inference, {}, ctx.policies) } catch { size = null }
    return { inference, size, problem: null }
  }

  async function editPicture(sessionId: string, input: Parameters<ScratchJobs['editPicture']>[1]): Promise<MediaItem> {
    const ctx = await context()
    const { store, policies } = ctx
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const references = [...new Set(input.references ?? [])]
    if (references.length > 3) throw new Error('An edit takes at most 3 reference pictures.')
    const inference = await deps.inference(lookConfig(session.edits))
    const problem = inferenceProblem(inference, false)
    if (problem) throw new Error(problem.reason)
    const editing = inference.edit.definition.editing
    if (editing.mode !== 'instruction') throw new Error(`The ${inference.edit.definition.label} engine cannot edit a picture from an instruction: choose Qwen-Image for Edits in /config.`)
    if (references.length && !editsTakeReferences(inference)) throw new Error(`${inference.edit.definition.label} edits take no reference picture.`)
    const read = async (id: string, what: string) => {
      const found = await store.readMediaFile(sessionId, id)
      if (!found || found.item.kind !== 'picture' || found.item.state !== 'ready') throw new Error(`The ${what} is not a finished picture of this session.`)
      return found
    }
    const source = await read(input.source, 'picture to edit')
    const extra = await Promise.all(references.map((id) => read(id, 'reference')))
    const sources = [source, ...extra].map((found) => found.bytes)
    if (!sources.every(isCompletePng)) throw new Error('Edits work on PNG pictures; this one is not.')
    const size = pngSize(sources[0]!)
    const seed = input.seed ?? deps.seed()
    const names = sources.slice(1).map((_value, index) => `<image${index + 2}>`)
    const instruction = names.length && !/image\s*2/i.test(input.instruction)
      ? `${input.instruction} The reference picture${names.length > 1 ? 's are' : ' is'} ${names.join(', ')}.` : input.instruction
    const planned = planEdit(inference, { mode: 'instruction', instruction, keepFrame: false, seed, size })
    const slots = ['image', 'reference', 'reference_2', 'reference_3']
    const images = Object.fromEntries(sources.map((bytes, index) => [slots[index]!, { name: slots[index]!, bytes } as WorkflowValue]))
    const item = await store.createMedia(sessionId, {
      kind: 'picture', label: `Edit: ${input.instruction.trim()}`.slice(0, policies.validation.labelChars), state: 'running',
      picture: madePicture({ by: 'edited' }, [{ ref: mediaPictureRef(sessionId, input.source), label: source.item.label, how: 'edited' }, ...extra.map((found) => ({ ref: mediaPictureRef(sessionId, found.item.id), label: found.item.label, how: 'reference' as const }))], Date.now()),
      origin: { by: 'edit', source: input.source, instruction: input.instruction, references, engine: session.edits.engine, model: inference.edit.model.name ?? null, seed },
    })
    sessionOf.set(item.id, sessionId)
    try {
      await startRun(ctx, {
        ownerId: item.id, outputId: item.id, kind: 'edit',
        input: async () => ({ workflow: planned.workflow, parameters: { ...withoutControlNotes(withoutRecipeNotes({ ...planned.parameters })), ...images } as Record<string, WorkflowValue> }),
        complete: async (png) => { await savePicture(store, sessionId, item.id, png); sessionOf.delete(item.id); return pictureAt(store, sessionId, item.id) },
        fail: pictureEnd(store, sessionId, item.id),
      })
    } catch (error) {
      sessionOf.delete(item.id)
      await store.removeMedia(sessionId, item.id).catch(() => {})
      throw error
    }
    return item
  }

  /** What a song is called in the bin when the call gives no label: the first words of its caption, past the section names ("Global Metadata:"). */
  const songLabel = (caption: string, chars: number): string => {
    const words = caption.replace(/(?:global metadata|vocal details|arrangement)\s*:/gi, ' ').split(/\s+/).filter(Boolean).slice(0, 6).join(' ')
    return (words || 'Song').slice(0, chars)
  }

  /** A song is an audio item of the bin, queued at once: Music 3 writes it from the caption and lyrics, and it is stored and probed like an upload. */
  async function makeMusic(sessionId: string, input: Parameters<ScratchJobs['makeMusic']>[1]): Promise<MediaItem> {
    const ctx = await context()
    const { store, policies } = ctx
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const seed = input.seed ?? deps.seed()
    const request = { caption: input.caption, lyrics: input.lyrics, seconds: input.seconds, seed }
    const tuning = { ...session.music }
    const label = (input.label?.trim() || songLabel(input.caption, policies.validation.labelChars)).slice(0, policies.validation.labelChars)
    const item = await store.createMedia(sessionId, {
      kind: 'audio', label, state: 'running',
      origin: { by: 'music', caption: input.caption, lyrics: input.lyrics, seconds: input.seconds, seed, model: tuning.model ?? '', steps: tuning.steps ?? 0 },
    })
    sessionOf.set(item.id, sessionId)
    try {
      track(ctx, sessionId, item.id, 'Starting the song', async ({ signal, progress }) => {
        const run = deps.runSong ?? (async (...args: Parameters<SongRunner>) => (await import('~/server/audio/music')).runMusic(...args))
        const result = await run({ request, tuning }, {
          workspaceId: ctx.workspaceId, jobId: `video:music:${item.id}`, parentId: currentAgentTurn(), signal,
          progress: (stage: string, value?: { value: number; max: number } | null) => progress(stage, value ?? null),
        })
        signal.throwIfAborted()
        progress('Saving the song')
        const probe = await probeOf(ctx, `song.${result.ext}`, result.bytes)
        signal.throwIfAborted()
        await store.patchMedia(sessionId, item.id, { origin: { by: 'music', ...request, model: result.recipe.model, steps: result.recipe.steps } })
        await store.saveMediaFile(sessionId, item.id, result.bytes, { ext: result.ext, type: result.mime, width: null, height: null, seconds: Math.round(probe.durationMs / 10) / 100, audio: null })
        sessionOf.delete(item.id)
      }, async (outcome) => {
        await pictureEnd(store, sessionId, item.id)(outcome.status === 'failed' ? 'error' : 'cancelled', outcome.error)
      })
    } catch (error) {
      sessionOf.delete(item.id)
      await store.removeMedia(sessionId, item.id).catch(() => {})
      throw error
    }
    return item
  }

  // ---- imports --------------------------------------------------------------------------

  /** A finished picture copied into the bin from another picture of the app (`picture`: what it carries with it): saved as a PNG with its thumbnail. */
  async function addPicture(sessionId: string, input: { label: string; origin: MediaItem['origin']; png: Uint8Array; picture: StoredPicture }): Promise<MediaItem> {
    const { store, policies } = await context()
    if (input.png.byteLength > policies.video.scratch.mediaBytes.picture) throw new Error(`A picture can weigh at most ${Math.floor(policies.video.scratch.mediaBytes.picture / 1_000_000)} MB.`)
    const item = await store.createMedia(sessionId, { kind: 'picture', label: input.label.slice(0, policies.validation.labelChars), origin: input.origin, state: 'running', picture: input.picture })
    try {
      const saved = await savePicture(store, sessionId, item.id, input.png)
      // vision never runs again on a copy that came with its record
      if (!input.picture.vision) queueVision([{ ...pictureAt(store, sessionId, item.id), bytes: input.png }])
      return saved
    } catch (error) { await store.removeMedia(sessionId, item.id).catch(() => {}); throw error }
  }

  /** An uploaded file: pictures become PNGs, videos and audio are probed (their length, size and sound) and videos get a poster. */
  async function importFile(sessionId: string, file: { name: string; type: string; bytes: Uint8Array }): Promise<MediaItem> {
    const ctx = await context()
    const { store, policies } = ctx
    const kind = classifyUpload(file.name, file.type)
    if (!kind) throw new Error(`"${file.name}" is not a picture, video or audio file Scratch takes (png, jpg, webp, mp4, webm, mov, wav, mp3, flac, ogg, m4a).`)
    const limit = policies.video.scratch.mediaBytes[kind.kind]
    if (file.bytes.byteLength > limit) throw new Error(`"${file.name}" is larger than the ${Math.floor(limit / 1_000_000)} MB limit for ${kind.kind === 'audio' ? 'audio' : `${kind.kind}s`}.`)
    // pictures come in only through Image › Import (a drop or "Add from imports" copies them): no file picture is taken here
    if (kind.kind === 'picture') throw new Error(`"${file.name}" is a picture: pictures come in through Image › Import, then "Add from imports" or a drag from it.`)
    const label = (file.name.replace(/\.[^.]+$/, '') || file.name).slice(0, policies.validation.labelChars)
    const item = await store.createMedia(sessionId, { kind: kind.kind, label, state: 'running', origin: { by: 'upload', filename: file.name } })
    try {
      const name = `in.${kind.ext}`
      const probe = await probeOf(ctx, name, file.bytes)
      const facts: Omit<MediaFile, 'bytes'> = {
        ext: kind.ext, type: kind.type, width: probe.video?.width ?? null, height: probe.video?.height ?? null,
        seconds: Math.round(probe.durationMs / 10) / 100, audio: kind.kind === 'video' ? Boolean(probe.audio) : null,
      }
      if (kind.kind === 'video' && !probe.video) throw new Error(`"${file.name}" has no picture in it.`)
      if (kind.kind === 'audio' && !probe.audio) throw new Error(`"${file.name}" has no sound in it.`)
      const saved = await store.saveMediaFile(sessionId, item.id, file.bytes, facts)
      if (kind.kind === 'video') {
        const poster = await posterOf(ctx, name, file.bytes)
        if (poster) await store.saveMediaThumb(sessionId, item.id, poster).catch(() => {})
      }
      return saved
    } catch (error) {
      await store.removeMedia(sessionId, item.id).catch(() => {})
      throw error
    }
  }

  // ---- frames and clips -----------------------------------------------------------------

  async function readyTake(store: ScratchStore, sessionId: string, takeId: string): Promise<ScratchTake> {
    const take = await store.take(sessionId, takeId)
    if (!take) throw new Error('That take no longer exists.')
    if (take.state !== 'ready') throw new Error(`Take ${take.number} is ${take.state}: only a finished take has frames and a clip to cut.`)
    return take
  }
  const takeLength = (take: ScratchTake) => take.seconds ?? take.frames / H3_FPS

  async function extractFrame(sessionId: string, input: { take: string; at: number | 'last' }): Promise<MediaItem> {
    const ctx = await context()
    const { store } = ctx
    const take = await readyTake(store, sessionId, input.take)
    const length = takeLength(take)
    const at = input.at === 'last' ? Math.max(0, length - 1 / H3_FPS) : Math.min(Math.max(0, input.at), length - 1 / H3_FPS)
    const label = `Take ${take.number}, ${input.at === 'last' ? 'last frame' : `frame at ${Math.round(at * 100) / 100} s`}`
    const item = await store.createMedia(sessionId, { kind: 'picture', label, state: 'running', origin: { by: 'frame', take: take.id, at }, picture: madePicture({ by: 'frame' }, [], Date.now()) })
    sessionOf.set(item.id, sessionId)
    track(ctx, sessionId, item.id, 'Cutting the frame', async ({ signal, progress }) => {
      const clip = await store.openTakeClip(sessionId, take.id)
      if (!clip) throw new Error('The take\'s clip is missing from the workspace.')
      progress('Cutting the frame')
      const { files } = await mediaJob(ctx, { jobId: mediaId('frame'), signal, progress }, { op: 'frames', input: 'clip.mp4', at: [at], output: 'frame' }, [{ name: 'clip.mp4', stream: clip }])
      signal.throwIfAborted()
      await savePicture(store, sessionId, item.id, files[0]!)
      queueVision([{ ...pictureAt(store, sessionId, item.id), bytes: files[0]! }])
    }, async (outcome) => {
      await pictureEnd(store, sessionId, item.id)(outcome.status === 'failed' ? 'error' : 'cancelled', outcome.error)
    })
    return item
  }

  /**
   * H3Test: the latest frame of a take, from its last seconds, where every face's mouth is closed (the vision service's mouth
   * points), saved as a picture: a video that follows starts on it, so it never opens mid-word on the speech that ended the take
   * before. A take with no face to read, or vision off, gives its last frame.
   */
  async function quietFrame(sessionId: string, takeId: string): Promise<MediaItem> {
    const ctx = await context()
    const { store } = ctx
    const take = await readyTake(store, sessionId, takeId)
    const last = Math.max(0, takeLength(take) - 1 / H3_FPS)
    // newest first: the first closed mouth found is the latest one
    const times = Array.from({ length: QUIET_SAMPLES }, (_, index) => Math.max(0, Math.round((last - index * QUIET_STEP) * 1000) / 1000)).filter((at, index, all) => all.indexOf(at) === index)
    const item = await store.createMedia(sessionId, { kind: 'picture', label: `Take ${take.number}, last closed-mouth frame`, state: 'running', origin: { by: 'frame', take: take.id, at: last, quiet: true }, picture: madePicture({ by: 'frame' }, [], Date.now()) })
    sessionOf.set(item.id, sessionId)
    track(ctx, sessionId, item.id, 'Finding a frame with the mouth closed', async ({ signal, progress }) => {
      const clip = await store.openTakeClip(sessionId, take.id)
      if (!clip) throw new Error('The take\'s clip is missing from the workspace.')
      progress('Cutting frames')
      // named in the order asked (frame-1 is the newest), so each frame is read against its own time
      const { files } = await mediaJob(ctx, { jobId: mediaId('quiet'), signal, progress }, { op: 'frames', input: 'clip.mp4', at: times, output: 'frame' }, [{ name: 'clip.mp4', stream: clip }], times.map((_, index) => `frame-${index + 1}.png`))
      signal.throwIfAborted()
      progress('Reading the mouths')
      let chosen = 0
      try {
        const opens: (number | null)[] = []
        for (const bytes of files) {
          const result = await analyzePicture(bytes, { signal })
          const mouths = result.people.flatMap((person) => person.face?.mouth ? [person.face.mouth.open] : [])
          const open = mouths.length ? Math.max(...mouths) : null
          opens.push(open)
          if (open !== null && open <= QUIET_OPEN) break
        }
        const closed = opens.findIndex((open) => open !== null && open <= QUIET_OPEN)
        const read = opens.flatMap((open, index) => open === null ? [] : [{ open, index }])
        chosen = closed >= 0 ? closed : read.length ? read.reduce((best, one) => one.open < best.open ? one : best).index : 0
      } catch (error) {
        if (signal.aborted) throw error
        chosen = 0
      }
      await store.patchMedia(sessionId, item.id, { origin: { by: 'frame', take: take.id, at: times[chosen]!, quiet: true }, label: `Take ${take.number}, mouth closed at ${times[chosen]!.toFixed(2)} s` })
      await savePicture(store, sessionId, item.id, files[chosen]!)
      queueVision([{ ...pictureAt(store, sessionId, item.id), bytes: files[chosen]! }])
    }, async (outcome) => {
      await pictureEnd(store, sessionId, item.id)(outcome.status === 'failed' ? 'error' : 'cancelled', outcome.error)
    })
    return item
  }

  async function cutClip(sessionId: string, input: { take: string; from: number; to: number }, then?: (item: MediaItem | null, error?: string | null) => Promise<void>): Promise<MediaItem> {
    const ctx = await context()
    const { store } = ctx
    const take = await readyTake(store, sessionId, input.take)
    const length = takeLength(take)
    const from = Math.max(0, Math.min(input.from, length))
    const to = Math.max(0, Math.min(input.to, length))
    if (to - from < 0.5) throw new Error('A clip needs at least half a second: set `to` after `from`.')
    const item = await store.createMedia(sessionId, { kind: 'video', label: `Take ${take.number}, ${from.toFixed(1)}–${to.toFixed(1)} s`, state: 'running', origin: { by: 'clip', take: take.id, from, to } })
    sessionOf.set(item.id, sessionId)
    track(ctx, sessionId, item.id, 'Cutting the clip', async ({ signal, progress }) => {
      const clip = await store.openTakeClip(sessionId, take.id)
      if (!clip) throw new Error('The take\'s clip is missing from the workspace.')
      const startFrames = Math.round(from * H3_FPS)
      const endFrames = Math.max(0, take.frames - Math.round(to * H3_FPS))
      // one clip assembled with its ends trimmed, its sound kept
      const jobId = mediaId('cut')
      try {
        await mediaService.run({
          op: 'assemble', fps: H3_FPS, size: { width: take.clip.width, height: take.clip.height }, codec: 'h264', quality: 'final', output: 'cut.mp4', clipAudio: 'keep',
          clips: [{ input: 'clip.mp4', trimStartFrames: startFrames, trimEndFrames: endFrames, transition: 'cut' }],
        }, [{ name: 'clip.mp4', stream: clip }], {
          workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal, onProgress: (value) => progress(value.stage, { value: value.value, max: value.max }),
        })
        signal.throwIfAborted()
        progress('Saving the clip')
        const cut = await bytesOf(await mediaService.download(jobId, 'cut.mp4'))
        await store.saveMediaFile(sessionId, item.id, cut, { ext: 'mp4', type: 'video/mp4', width: take.clip.width, height: take.clip.height, seconds: Math.round((to - from) * 100) / 100, audio: true })
        const poster = await posterOf(ctx, 'cut.mp4', cut, signal)
        if (poster) await store.saveMediaThumb(sessionId, item.id, poster).catch(() => {})
        // what the clip was cut for (a reference on a video) once it is ready; the clip stays in the bin either way
        // what the clip was cut for (a reference on a video) once it is ready; its own failure is the caller's to say
        if (then) await then(await store.mediaItem(sessionId, item.id), null).catch(() => {})
      } finally {
        await mediaService.cleanup(jobId)
      }
    }, async (outcome) => {
      await pictureEnd(store, sessionId, item.id)(outcome.status === 'failed' ? 'error' : 'cancelled', outcome.error)
      // the caller waiting on the clip hears that there is none
      if (then) await then(null, outcome.error ?? (outcome.status === 'cancelled' ? 'Cutting the clip was stopped.' : 'Cutting the clip failed.')).catch(() => {})
    })
    return item
  }

  async function poster(sessionId: string, takeId: string): Promise<void> {
    const ctx = await context()
    const clip = await ctx.store.openTakeClip(sessionId, takeId)
    if (!clip) return
    const made = await posterOf(ctx, 'clip.mp4', clip)
    if (made) await ctx.store.saveTakeFile(sessionId, takeId, 'poster', made)
  }

  async function lastFrame(sessionId: string, takeId: string): Promise<Uint8Array> {
    const ctx = await context()
    const have = await ctx.store.readTakeFile(sessionId, takeId, 'last')
    if (have) return have
    const take = await readyTake(ctx.store, sessionId, takeId)
    const clip = await ctx.store.openTakeClip(sessionId, takeId)
    if (!clip) throw new Error('The take\'s clip is missing from the workspace.')
    // rounded down to the media service's millisecond seek: rounded up it passes the last frame (15.0417 s as 15.042) and nothing is written
    const { files } = await mediaJob(ctx, { jobId: mediaId('last') }, { op: 'frames', input: 'clip.mp4', at: [Math.max(0, Math.floor((takeLength(take) - 1 / H3_FPS) * 1000) / 1000)], output: 'frame' }, [{ name: 'clip.mp4', stream: clip }])
    await ctx.store.saveTakeFile(sessionId, takeId, 'last', files[0]!)
    return files[0]!
  }

  async function sheets(sessionId: string, takeId: string): Promise<{ whole: Uint8Array; opening: Uint8Array }> {
    const ctx = await context()
    const take = await readyTake(ctx.store, sessionId, takeId)
    const seconds = takeLength(take)
    const sheet = async (at: number[]) => {
      const clip = await ctx.store.openTakeClip(sessionId, takeId)
      if (!clip) throw new Error('The take\'s clip is missing from the workspace.')
      const { files } = await mediaJob(ctx, { jobId: mediaId('sheet') }, { op: 'frames', input: 'clip.mp4', at, size: { width: SHEET_TILE, height: SHEET_TILE }, sheet: { columns: 4, label: true }, output: 'sheet' }, [{ name: 'clip.mp4', stream: clip }])
      return files[0]!
    }
    const last = seconds - 1 / H3_FPS
    // the whole take from its first frame to its last (kept beside the clip), or its first second, every third frame, where a jump shows
    const whole = await ctx.store.readTakeFile(sessionId, takeId, 'sheet') ?? await (async () => {
      const made = await sheet(Array.from({ length: SHEET_FRAMES }, (_, index) => Math.max(0, Math.min(last, seconds * index / (SHEET_FRAMES - 1)))))
      await ctx.store.saveTakeFile(sessionId, takeId, 'sheet', made)
      return made
    })()
    const opening = await sheet(Array.from({ length: SHEET_FRAMES }, (_, index) => Math.max(0, Math.min(last, (index * 3) / H3_FPS))))
    return { whole, opening }
  }

  // ---- takes ----------------------------------------------------------------------------

  /** Reads every media key a take's clip names: a bin item, or `take:<id>` for another take's clip. */
  async function readMedia(store: ScratchStore, sessionId: string, keys: string[]): Promise<Record<string, H3Media>> {
    const found: Record<string, H3Media> = {}
    for (const key of keys) {
      const takeId = takeOfKey(key)
      if (takeId) {
        const bytes = await store.readTakeFile(sessionId, takeId, 'clip')
        if (!bytes) throw new Error('A take this clip continues is gone.')
        found[key] = { bytes, name: `take-${takeId.slice(0, 8)}.mp4`, type: 'video/mp4' }
        continue
      }
      const file = await store.readMediaFile(sessionId, key)
      if (!file?.item.file) throw new Error('A picture, video or audio clip of this take is missing from the bin.')
      found[key] = { bytes: file.bytes, name: `${key.slice(0, 8)}.${file.item.file.ext}`, type: file.item.file.type }
    }
    return found
  }

  /** Whether every key of a clip is ready to read now: a ready bin item, or a ready take. */
  async function missingKey(store: ScratchStore, sessionId: string, keys: string[]): Promise<string | null> {
    for (const key of keys) {
      const takeId = takeOfKey(key)
      if (takeId) {
        const take = await store.take(sessionId, takeId)
        if (take?.state !== 'ready') return take ? `Take ${take.number} is ${take.state}: a clip can only continue a finished take.` : 'The take this clip continues is gone.'
        continue
      }
      const item = await store.mediaItem(sessionId, key)
      if (!item) return 'Something the draft uses is no longer in the bin.'
      if (item.state !== 'ready') return `"${item.label}" is ${item.state === 'running' ? 'still being made' : 'not usable'}: wait for it or take it out of the draft.`
    }
    return null
  }

  /** A row's first finished take is the one it uses until the user chooses another. */
  async function chooseIfFirst(store: ScratchStore, sessionId: string, rowId: string, takeId: string): Promise<void> {
    const takes = await store.takes(sessionId)
    await store.update(sessionId, (session) => {
      const row = session.rows.find((item) => item.id === rowId)
      // an H3Test's newest output is its active one unless the user made another active: nothing is chosen for them
      if (!row || session.kind === 'test' || chosenTake(row, takes)) return session
      return { ...session, rows: session.rows.map((item) => item.id === rowId ? { ...item, chosenTakeId: takeId } : item) }
    })
  }

  function startTake(ctx: Context, sessionId: string, take: ScratchTake): void {
    const { store } = ctx
    const jobId = `video:take:${take.id}`
    track(ctx, sessionId, take.id, 'Waiting in line', async ({ signal, progress }) => {
      await inLine(ctx.workspaceId, signal, () => progress('Waiting for the take before it'), async () => {
        await store.patchTake(sessionId, take.id, { state: 'running', error: null, timings: { ...take.timings, startedAt: Date.now() } })
        progress('Starting')
        const files = await readMedia(store, sessionId, clipKeys(take.clip))
        const run = deps.runClip ?? (async (...args: Parameters<ClipRunner>) => (await import('~/server/video/h3')).runH3Clip(...args))
        const result = await run(
          { clip: take.clip, prompt: take.prompt, tuning: take.tuning, media: files },
          { workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal, progress: (stage: string, value?: { value: number; max: number } | null) => progress(stage, value ?? null) },
        )
        signal.throwIfAborted()
        progress('Saving the clip')
        await store.saveTakeClip(sessionId, take.id, result.bytes)
        await store.patchTake(sessionId, take.id, {
          state: 'ready', error: null, recipe: result.recipe, seconds: result.seconds,
          timings: { ...(await store.take(sessionId, take.id))!.timings, finishedAt: Date.now() },
        })
        if (take.rowId) await chooseIfFirst(store, sessionId, take.rowId, take.id).catch(() => {})
      })
      // the card's picture; a take is ready without it
      await poster(sessionId, take.id).catch(() => {})
      // Scratch has no judge: nothing looks at a take or a picture; the row after starts from the ends the row planned and what the user says
    }, takeEnded(store, sessionId, take.id))
  }

  /** How a take that did not finish is kept: one the user stopped is gone; one stopped by anything else (a closing workspace) stays in an H3Test, marked. */
  function takeEnded(store: ScratchStore, sessionId: string, takeId: string): (outcome: Outcome) => Promise<void> {
    return async (outcome) => {
      const current = await store.take(sessionId, takeId)
      if (!current) return
      if (outcome.status === 'cancelled' && (outcome.byUser || (await store.session(sessionId))?.kind !== 'test')) { await store.removeTake(sessionId, takeId); return }
      await store.patchTake(sessionId, takeId, { state: outcome.status, error: outcome.error ?? (outcome.status === 'cancelled' ? 'Interrupted before it finished.' : null), timings: { ...current.timings, finishedAt: Date.now() } })
    }
  }

  /**
   * H3Test's Clean sound: a new take of the source's video with its clip, words and seed, made by the sound pass alone on the
   * source's clip (its picture kept), waiting in the video line like a render. It takes the source's place as the active output
   * when the source was the one made active.
   */
  async function cleanSound(sessionId: string, takeId: string): Promise<ScratchTake> {
    const ctx = await context()
    const { store } = ctx
    const source = await store.take(sessionId, takeId)
    if (!source) throw new Error('This output no longer exists.')
    if (source.state !== 'ready') throw new Error('Only a finished output can have its sound cleaned.')
    const tuning = { ...source.tuning, sound: { ...source.tuning.sound ?? { steps: 8, denoise: 0.7 }, pass: 'on' as const } }
    const take = await store.createTake(sessionId, {
      id: uuidv7(), rowId: source.rowId, clip: source.clip, words: source.words, prompt: source.prompt, tuning, frames: source.frames,
      ...source.lane ? { lane: source.lane } : {}, soundFrom: source.id,
    })
    const jobId = `video:take:${take.id}`
    track(ctx, sessionId, take.id, 'Waiting in line', async ({ signal, progress }) => {
      await inLine(ctx.workspaceId, signal, () => progress('Waiting for the take before it'), async () => {
        await store.patchTake(sessionId, take.id, { state: 'running', error: null, timings: { ...take.timings, startedAt: Date.now() } })
        progress('Starting')
        const stream = await store.openTakeClip(sessionId, source.id)
        if (!stream) throw new Error('The output\'s clip is missing from the workspace.')
        const run = deps.cleanClip ?? (async (...args: Parameters<SoundRunner>) => (await import('~/server/video/h3')).runH3SoundPass(...args))
        const bytes = await run(
          { bytes: await bytesOf(stream), clip: source.clip, prompt: source.prompt, tuning, frames: source.frames },
          { workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal, progress: (stage: string, value?: { value: number; max: number } | null) => progress(stage, value ?? null) },
        )
        signal.throwIfAborted()
        progress('Saving the clip')
        await store.saveTakeClip(sessionId, take.id, bytes)
        await store.patchTake(sessionId, take.id, {
          state: 'ready', error: null, recipe: source.recipe ? { ...source.recipe, sound: true } : null, seconds: source.seconds,
          timings: { ...(await store.take(sessionId, take.id))!.timings, finishedAt: Date.now() },
        })
        const cleans = (row: { id: string; chosenTakeId: string | null }) => row.id === take.rowId && row.chosenTakeId === source.id
        await store.update(sessionId, (session) => session.rows.some(cleans) ? { ...session, rows: session.rows.map((row) => cleans(row) ? { ...row, chosenTakeId: take.id } : row) } : session)
      })
      await poster(sessionId, take.id).catch(() => {})
    }, takeEnded(store, sessionId, take.id))
    return take
  }

  async function render(sessionId: string, input: { variations?: number; seed?: number | null } = {}): Promise<ScratchTake[]> {
    const ctx = await context()
    const { store, policies } = ctx
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    // a chosen checkpoint is checked against the library (still installed, not a turbo merge under a LoRA mode)
    const chosen = Boolean(session.video.checkpoints?.frames || session.video.checkpoints?.references)
    const facts = chosen ? await (deps.checkpoints ?? checkpointFacts)() : undefined
    const planned = plannedClip(session, facts)
    if (planned.problems.length) throw new Error(`The draft cannot render yet: ${planned.problems.join(' ')}`)
    const missing = await missingKey(store, sessionId, clipKeys(planned.clip))
    if (missing) throw new Error(missing)
    const count = Math.min(policies.video.scratch.variationsMax, Math.max(1, Math.round(input.variations ?? session.video.variations)))
    const fixed = input.seed !== undefined ? input.seed : session.video.seed
    const takes: ScratchTake[] = []
    for (let index = 0; index < count; index++) {
      const seed = fixed != null ? fixed + index : deps.seed()
      const take = await store.createTake(sessionId, { id: uuidv7(), clip: planned.clip, words: planned.words, prompt: planned.prompt, tuning: tuningOf(session.video, seed, planned.clip.task, facts?.checkpoints), frames: planned.frames })
      takes.push(take)
      startTake(ctx, sessionId, take)
    }
    return takes
  }

  /** Takes of one row of the string: row 1 from its picture, a later row continuing the chosen take of the row above (the planner and the checks are `render`'s, on the row's own draft). */
  async function renderRow(sessionId: string, rowId: string, input: RenderInput = {}): Promise<ScratchTake[]> {
    const ctx = await context()
    const { store, policies } = ctx
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const row = session.rows.find((item) => item.id === rowId)
    if (!row) throw new Error('There is no such row.')
    const all = await store.takes(sessionId)
    // an H3Test recipe runs its own setup (mode, canvas, sound pass, LoRAs, checkpoints) over the session's
    const recipe = input.recipe ? recipeOf(input.recipe) : null
    const nsfw = recipe?.nsfw && !session.recipes?.[recipe.id]?.loras
      ? (await (await import('~/server/video/h3-options')).h3Options()).loras.map((lora) => lora.name).filter((name) => /nsfw/i.test(name)).sort((a, b) => Number(/hmnsfw/i.test(b)) - Number(/hmnsfw/i.test(a)))
      : []
    const video = recipe ? recipeVideo(session.video, recipe, session.recipes?.[recipe.id], nsfw) : session.video
    const draft = rowDraft(session, row, all)
    // H3Test: the inputs as the prompt decides them (the service has brought the prompt in line with them just before)
    if (session.kind === 'test') draft.parts = testRenderParts(draft.parts, await store.media(sessionId), row.words.raw ?? '')
    const rowSession = { ...session, draft, video: { ...video, seconds: row.seconds } }
    const chosen = Boolean(video.checkpoints?.frames || video.checkpoints?.references)
    const facts = chosen ? await (deps.checkpoints ?? checkpointFacts)() : undefined
    const planned = plannedClip(rowSession, facts)
    const problems = [...rowProblems(session, row, all), ...planned.problems]
    if (problems.length) throw new Error(`The row cannot render yet: ${problems.join(' ')}`)
    const missing = await missingKey(store, sessionId, clipKeys(planned.clip))
    if (missing) throw new Error(missing)
    const count = Math.min(policies.video.scratch.variationsMax, Math.max(1, Math.round(input.variations ?? video.variations)))
    const fixed = input.seed ?? row.seed ?? session.video.seed
    const takes: ScratchTake[] = []
    for (let index = 0; index < count; index++) {
      const seed = fixed != null ? fixed + index : deps.seed()
      const take = await store.createTake(sessionId, {
        id: uuidv7(), rowId, clip: planned.clip, words: planned.words, prompt: planned.prompt, tuning: tuningOf(rowSession.video, seed, planned.clip.task, facts?.checkpoints), frames: planned.frames,
        ...recipe ? { lane: recipe.id } : {},
      })
      takes.push(take)
      startTake(ctx, sessionId, take)
    }
    return takes
  }

  // ---- the stitch -----------------------------------------------------------------------

  /** Every row's chosen take joined in order into one video of the bin (each continuation's repeated opening dropped, each clip's sound kept and levelled). */
  async function stitch(sessionId: string): Promise<MediaItem> {
    const ctx = await context()
    const { store } = ctx
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    const all = await store.takes(sessionId)
    const test = session.kind === 'test'
    const plan = stitchPlan(session, all)
    if (plan.problems.length) throw new Error(`${test ? 'The videos' : 'The string'} cannot be stitched yet: ${plan.problems.join(' ')}`)
    const byId = new Map(all.map((take) => [take.id, take]))
    const seconds = plan.clips.reduce((sum, clip) => sum + takeLength(byId.get(clip.takeId)!) - clip.overlapFrames / H3_FPS, 0)
    const item = await store.createMedia(sessionId, { kind: 'video', label: test ? 'Stitched videos' : 'Stitched string', state: 'running', origin: { by: 'stitch', takes: plan.clips.map((clip) => clip.takeId) } })
    sessionOf.set(item.id, sessionId)
    track(ctx, sessionId, item.id, test ? 'Stitching the videos' : 'Stitching the string', async ({ signal, progress }) => {
      const inputs: MediaInput[] = []
      for (const [index, clip] of plan.clips.entries()) {
        const stream = await store.openTakeClip(sessionId, clip.takeId)
        if (!stream) throw new Error('A chosen take\'s clip is missing from the workspace.')
        inputs.push({ name: `c${index}.mp4`, stream })
      }
      const { H3_LOUDNESS } = await import('~/server/video/h3')
      // an H3Test's outputs come from recipes of different canvases (Fastest's 1216 beside Quality's 1344): the largest of them sets the size
      const size = test
        ? plan.clips.map((clip) => byId.get(clip.takeId)!.clip).reduce((best, clip) => clip.width * clip.height > best.width * best.height ? { width: clip.width, height: clip.height } : best, { width: 0, height: 0 })
        : session.video.size
      const jobId = mediaId('stitch')
      try {
        await mediaService.run({
          op: 'assemble', fps: H3_FPS, size, codec: 'h264', quality: 'final', output: 'string.mp4',
          // each clip's own sound with a short dip at the joins, the whole string at the film loudness
          clipAudio: 'keep', audioFadeMs: 30, loudness: H3_LOUDNESS,
          // a continuation dissolves over the frames it repeats (picture and sound); anything else cuts
          clips: plan.clips.map((clip, index) => clip.overlapFrames > 0
            ? { input: `c${index}.mp4`, transition: 'dissolve' as const, overlapFrames: clip.overlapFrames }
            : { input: `c${index}.mp4`, transition: 'cut' as const }),
        }, inputs, {
          workspaceId: ctx.workspaceId, jobId, parentId: currentAgentTurn(), signal, onProgress: (value) => progress(value.stage, { value: value.value, max: value.max }),
        })
        signal.throwIfAborted()
        progress('Saving the video')
        const joined = await bytesOf(await mediaService.download(jobId, 'string.mp4'))
        await store.saveMediaFile(sessionId, item.id, joined, { ext: 'mp4', type: 'video/mp4', width: size.width, height: size.height, seconds: Math.round(seconds * 100) / 100, audio: true })
        const poster = await posterOf(ctx, 'string.mp4', joined, signal)
        if (poster) await store.saveMediaThumb(sessionId, item.id, poster).catch(() => {})
        sessionOf.delete(item.id)
      } finally {
        await mediaService.cleanup(jobId)
      }
    }, async (outcome) => {
      await pictureEnd(store, sessionId, item.id)(outcome.status === 'failed' ? 'error' : 'cancelled', outcome.error)
    })
    return item
  }

  // ---- stopping and following -----------------------------------------------------------

  async function cancelById(id: string): Promise<boolean> {
    const tracked = work.get(id)
    if (tracked?.job.running) {
      tracked.byUser = true
      tracked.controller.abort(new Error('Cancelled.'))
      await tracked.finished
      return true
    }
    if (idle().running(id)) { await idle().cancel(id); return true }
    return false
  }

  const sessionRuns = (sessionId?: string): ImageJob[] => {
    const now = Date.now()
    const live = [...work.values()].filter((item) => sessionId === undefined || item.sessionId === sessionId).map((item) => structuredClone(item.job))
    const images = idle().list().filter((job) => (sessionId === undefined || sessionOf.get(job.ownerId) === sessionId) && !work.has(job.ownerId) && (job.running || (job.finishedAt !== null && now - job.finishedAt < keepMs)))
    return [...live.filter((job) => job.running || (job.finishedAt !== null && now - job.finishedAt < keepMs)), ...images]
  }

  return {
    render, renderRow, stitch, cleanSound, makePicture, pictureSetup, editPicture, makeMusic, extractFrame, quietFrame, cutClip, poster, lastFrame, sheets, importFile, addPicture,
    cancel: (_sessionId: string, ownerId: string) => cancelById(ownerId),
    running,

    async cancelSession(sessionId: string): Promise<number> {
      const { store } = await context()
      const view = await store.view(sessionId).catch(() => null)
      const ids = new Set([...(view?.takes ?? []).map((item) => item.id), ...(view?.media ?? []).map((item) => item.id), ...[...work.values()].filter((item) => item.sessionId === sessionId).map((item) => item.job.ownerId)])
      const stopped = await Promise.all([...ids].map(cancelById))
      return stopped.filter(Boolean).length
    },

    async wait(sessionId: string, ownerIds: string[], ms: number, signal?: AbortSignal): Promise<ImageJob[]> {
      const owners = ownerIds.length ? ownerIds : sessionRuns(sessionId).filter((job) => job.running).map((job) => job.ownerId)
      const settled = Promise.all(owners.map(async (id) => {
        const tracked = work.get(id)
        if (tracked) await tracked.finished
        else await idle().wait(id)
      }))
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, ms)
        const done = () => { clearTimeout(timer); resolve() }
        signal?.addEventListener('abort', done, { once: true })
        void settled.then(done, done)
        if (signal?.aborted) done()
      })
      const owned = new Set(owners)
      return sessionRuns(sessionId).filter((job) => owned.has(job.ownerId))
    },

    /** Items a process that ended left queued or running: no run is live for them, so they failed. */
    async settle(sessionId: string): Promise<void> {
      const { store } = await context()
      const view = await store.view(sessionId).catch(() => null)
      if (!view) return
      const reason = 'Interrupted by a restart.'
      for (const take of view.takes) if (takeBusy(take) && !running(take.id)) await store.patchTake(sessionId, take.id, { state: 'failed', error: reason }).catch(() => {})
      for (const item of view.media) if (item.state === 'running' && !running(item.id)) await store.patchMedia(sessionId, item.id, { state: 'failed', error: reason }).catch(() => {})
    },

    list: (sessionId?: string): readonly ImageJob[] => sessionRuns(sessionId),

    async cancelAll(reason = 'The workspace closed.', workspaceId?: string): Promise<void> {
      const stopped = [...work.values()].filter((item) => item.job.running && (workspaceId === undefined || item.workspaceId === workspaceId))
      for (const item of stopped) item.controller.abort(new Error(reason))
      await Promise.all([...stopped.map((item) => item.finished), idle().cancelAll(reason, workspaceId)])
    },
  } satisfies ScratchJobs
}

export const scratchJobs = createScratchJobs(
  {
    store: scratchStore, policies: readPolicies,
    workspaceId: () => {
      const active = activeWorkspace()
      if (!active) throw new Error('No workspace is open.')
      return active.storeId
    },
    inference: async (config) => {
      const [{ resolveActiveImageInference }, { agentDocStore }] = await Promise.all([import('~/server/image-inference/active'), import('~/server/agent-docs/store')])
      return await resolveActiveImageInference(config, await agentDocStore.load())
    },
    seed: randomSeed,
    announce: (workspaceId, job) => { publish(`workspace:${workspaceId}`, 'image.run', job) },
    runs: defaultImageRunDeps,
  },
  processSingleton('video.work', () => new Map<string, Tracked>()),
  processSingleton('video.imageRuns', () => new Map()),
  processSingleton('video.lanes', () => new Map<string, Promise<void>>()),
)

// Runs write into the open workspace: stop them before it changes or closes.
beforeWorkspaceChange((storeId) => scratchJobs.cancelAll('The workspace closed.', storeId))

