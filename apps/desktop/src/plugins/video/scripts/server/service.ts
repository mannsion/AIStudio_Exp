import type { AppCatalog } from '~/lib/catalog/schema'
import type { JournalEntry } from '~/lib/journal/types'
import type { AgentFocus } from '~/lib/agents/focus'
import { engineRegistry } from '~/lib/engines'
import { uuidv7 } from '~/lib/ids'
import { clearAgentFocus, setAgentFocus } from '~/server/agents/focus'
import { enginePresets } from '~/server/h3/run-shot'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { plainArgs } from '~/server/journal'
import { videoLimits } from '~/server/video/limits'
import { SCRIPTS_AGENT, SCRIPTS_SUBJECT } from '../contracts/targets'
import type {
  Actor, DrawingView, EngineChoice, EntityKind, FilmSettings, FinishOp, LoraChoice, MediaFacts, ScriptsChange, ScriptFlow, ScriptsItem, ScriptsSession, ScriptsSummary, ScriptsView,
} from '../contracts/types'
import { applyChange, applyChanges, changeTarget } from '../domain/changes'
import { CANVAS, newSession } from '../domain/defaults'
import { canvasProblem } from '../domain/canvas'
import {
  basisOf, bodyOf, continuesOf, type DerivedInput, type DerivedShot, deriveScript, drawingAdultLoras, drawingKeyOf, drawingPrompt, editInstruction, editStyleOf, frameInstruction, frameKeyOf,
  captionPrompt, dressedOf, frameExpectation, lookInstruction, needsStandardTools, sheetSlots, triggerWords, viewInstruction, withoutWorn, wornWords,
} from '../domain/derive'
import { adultOf } from '../domain/defaults'
import { nameOf } from '../domain/state'
import type { ScriptsFinisher } from './finish'
import type { ScriptsDriver } from './driver'
import type { ScriptsStitcher } from './stitch'
import { type ScriptsJobs, tuningOf } from './jobs'
import { drawPromptStyle, jobChoice } from './pictures'
import type { ScriptsStore } from './store'

/** The H3 engine whose presets takes render at. */
const H3_ENGINE = 'minimax-h3'
/** The engines a new script draws on, first one the catalog has: Qwen-Image 2.1, else Krea 2, else FLUX 3 Image Klein. */
const IMAGE_ENGINES = ['qwen-image', 'krea2', 'flux3-klein'] as const
const FALLBACK_IMAGE_ENGINE = 'qwen-image'
/** The engines a new script edits and composes on, first one the catalog has with an edit workflow: Qwen-Image 2.1, else FLUX 3 Image Klein. */
const EDIT_ENGINES = ['qwen-image', 'flux3-klein'] as const
const FALLBACK_EDIT_ENGINE = 'qwen-image'
/** The most shots one render call takes, and the most takes of each. */
const MAX_SHOTS = 64
const MAX_TAKES = 8

export type ScriptsService = {
  list(): Promise<ScriptsSummary[]>
  view(id: string): Promise<ScriptsView | null>
  /** A new script: its flow, take preset and canvas when given (each checked), else today's defaults. */
  create(input: { name: string; flow?: ScriptFlow; preset?: string; canvas?: { width: number; height: number } }, actor: Actor): Promise<ScriptsSession>
  /** What a new script can start on: the take presets with their steps, and the preset and canvas it starts on when none is chosen. */
  newChoices(): Promise<{ presets: ScriptsView['presets']; preset: string; canvas: { width: number; height: number } }>
  /**
   * Stops everything of one script, in this order so nothing restarts: the drive is cleared and its loop stopped, Bit's turn and
   * every request waiting for him are stopped, then every queued and running drawing, look, frame, take, film and finishing run is
   * cancelled. One journal line; answers how many pieces of work it stopped and whether a drive was set.
   */
  stopAll(id: string, actor: Actor): Promise<{ stopped: number; drive: boolean }>
  remove(id: string): Promise<void>
  change(id: string, change: ScriptsChange, actor: Actor): Promise<ScriptsSession>
  changes(id: string, changes: ScriptsChange[], actor: Actor): Promise<ScriptsSession>
  /**
   * One drawing. A character has one picture made from words, its first appearance's front; every other picture of it is an edit of
   * that front (another appearance's front, a view, words given for a front it already has) unless `redraw` makes the front again.
   */
  draw(id: string, input: { entity: string; appearance: string; view: DrawingView; side: string | null; instruction?: string | null; caption?: string | null; redraw?: boolean }, actor: Actor): Promise<ScriptsItem>
  /**
   * Draws every missing view of an entity's look (its whole reference sheet): the front first, then, once it is drawn, every other
   * view as an edit of it, so the person or thing stays the same. Answers what was queued now.
   */
  drawSheet(id: string, input: { entity: string; appearance?: string | null; caption?: string | null }, actor: Actor): Promise<ScriptsItem[]>
  editDrawing(id: string, input: { item: string; instruction: string }, actor: Actor): Promise<ScriptsItem>
  /**
   * A dressed look of a shot (`set`, from its derivation's `looks`): the character's drawing dressed in its garment drawings, one edit
   * on its edit job; the one already made or being made for the same key is answered instead.
   */
  dressLook(id: string, input: { shot: string; set: string }, actor: Actor): Promise<ScriptsItem>
  /**
   * A shot's scene drawing (its first or last frame): the place with everyone placed as the shot's state says, made from their
   * reference drawings; `instruction` (Bit's or the user's own words) and `entities` (whose references go in) replace the derived ones.
   */
  composeFrame(id: string, input: { shot: string; role: 'first' | 'last'; instruction?: string | null; caption?: string | null; entities?: string[] | null }, actor: Actor): Promise<ScriptsItem>
  render(id: string, input: { shots: string[]; takes?: number }, actor: Actor): Promise<ScriptsItem[]>
  /** A finishing run of a ready take (48 or 60 fps, a 2× upscale, its sound or faces redone): a new take beside it, queued at once. */
  finish(id: string, input: { take: string; op: FinishOp }, actor: Actor): Promise<ScriptsItem>
  /** Every shot's chosen take stitched in story order into one film, with the script's joins (or these); a film item, made at once. */
  stitch(id: string, input: Partial<FilmSettings> | undefined, actor: Actor): Promise<ScriptsItem>
  cancel(id: string, itemId: string): Promise<void>
  removeItem(id: string, itemId: string): Promise<void>
  importFiles(id: string, files: { name: string; bytes: Uint8Array; type: string }[], target: ScriptsItem['for'] | null, actor: Actor): Promise<ScriptsItem[]>
  setFocus(id: string, focus: AgentFocus): void
  /** A line in the script's journal in words a person reads (what the drive decided and why). */
  note(id: string, text: string, actor: Actor): Promise<void>
}

/** What the service stands on; tests hand in fakes. */
export type ScriptsDeps = {
  store: ScriptsStore
  jobs: ScriptsJobs
  catalog: () => Promise<AppCatalog>
  /** Appends one journal line for the session; it never throws (the action is done by then). */
  journal: (sessionId: string, actor: Actor | undefined, entry: Pick<JournalEntry, 'action' | 'target' | 'result'> & { args: Record<string, unknown> }) => Promise<void>
  now: () => number
  /** A new time-ordered id. */
  id: () => string
  /** Whether the open workspace allows adult content: characters' base references are then bare, else in plain underwear. */
  nsfwAllowed?: () => Promise<boolean>
  /** The finishing runs of takes (./finish.ts); without it a take cannot be finished (tests). */
  finisher?: () => Promise<Pick<ScriptsFinisher, 'finish' | 'list' | 'cancel'>>
  /** The film stitcher (./stitch.ts); without it the takes cannot be stitched (tests). */
  stitcher?: () => Promise<Pick<ScriptsStitcher, 'stitch' | 'list' | 'cancel'>>
  /** The drive that runs in code (./driver.ts): started when a drive starts, stopped when it is cleared; without it nothing drives (tests). */
  driver?: () => Promise<Pick<ScriptsDriver, 'start' | 'stop'>>
  /** Stops Bit's turn on a script and every request waiting for him; without it there is no agent to stop (tests). */
  stopAgent?: (id: string) => Promise<void>
}

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31)

const noItemFor = (): ScriptsItem['for'] => ({ entity: null, appearance: null, drawing: null, view: null, shot: null, role: null })

/** The presets the H3 engine declares in the catalog, none when it declares none. */
function presetsOf(catalog: AppCatalog | null): { id: string; label: string; steps?: number }[] {
  if (!catalog) return []
  try {
    return enginePresets(engineRegistry(catalog).videoDeclaration(H3_ENGINE)).map((preset) => ({ id: preset.id, label: preset.label, ...typeof preset.references.steps === 'number' ? { steps: preset.references.steps } : {} }))
  } catch { return [] }
}

/**
 * The preset a new script starts on when none is chosen: the fast one first (measured: 8 steps run a take in about 70 s, the 40
 * dense steps of master 17 to 50 minutes), so a script drives continuously; master stays a choice.
 */
const defaultPreset = (presets: readonly { id: string }[]) => ['draft', 'take', 'master', 'final'].map((id) => presets.find((one) => one.id === id)?.id).find(Boolean) ?? presets[0]?.id ?? ''

/** The view that other views of an entity are edited from: a character's or object's front, a place's wide plate. */
const baseView = (kind: EntityKind): DrawingView => kind === 'place' ? 'wide' : 'front'

/** A picture job's choice on the safe path: the engine's standard text encoder and no LoRAs at all. */
const safeChoice = (choice: EngineChoice, standard: boolean): EngineChoice => standard ? { ...choice, loras: [], textEncoder: null } : choice

/** How long a queued or running item with no work behind it is given before a read calls it lost (its work may be registering). */
const ORPHAN_VIEW_MS = 30_000
/** How old a queued or running item must be before a stopped drive calls it lost (work just created is registered a moment later). */
const ORPHAN_GRACE_MS = 5_000
const INTERRUPTED = 'Interrupted: nothing is making it.'

/** The people a reference drawing holds: one for a character's picture, nobody for anything else. */
const referenceExpectation = (kind: EntityKind, view?: DrawingView) => kind !== 'character' ? { min: 0, max: 0, partial: false }
  // a tight portrait is often missed by the person detector: only a second person is wrong there, nobody found is fine
  : view === 'face' ? { min: 0, max: 1, partial: true } : { min: 1, max: 1, partial: false }

/** The script's medium: nothing is drawn without one. */
function mediumOf(session: ScriptsSession): string {
  const medium = session.story.medium?.trim()
  if (!medium) throw new Error('The script has no medium yet, so nothing can be drawn: set it first (Bit: set_story(medium="realistic photograph")).')
  return medium
}

const lowerFirst = (text: string) => text ? text[0]!.toLowerCase() + text.slice(1) : text

const sentence = (parts: readonly string[]) => [...new Set(parts.map((part) => part.trim()).filter(Boolean))].join(' ')

/** What kind of upload a file is, from its first bytes else its name: a picture (png, jpeg, webp), a video or audio. */
function classify(file: { name: string; type: string; bytes: Uint8Array }): { type: MediaFacts['type']; ext: string; contentType: string } | null {
  const b = file.bytes
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return { type: 'image', ext: 'png', contentType: 'image/png' }
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return { type: 'image', ext: 'jpg', contentType: 'image/jpeg' }
  if (b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 && b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50) return { type: 'image', ext: 'webp', contentType: 'image/webp' }
  const ext = /\.([A-Za-z0-9]{1,8})$/.exec(file.name)?.[1]?.toLowerCase() ?? ''
  const known: Record<string, [MediaFacts['type'], string]> = {
    mp4: ['video', 'video/mp4'], m4v: ['video', 'video/mp4'], webm: ['video', 'video/webm'], mov: ['video', 'video/quicktime'], mkv: ['video', 'video/x-matroska'],
    wav: ['audio', 'audio/wav'], mp3: ['audio', 'audio/mpeg'], flac: ['audio', 'audio/flac'], ogg: ['audio', 'audio/ogg'], m4a: ['audio', 'audio/mp4'],
  }
  const match = known[ext]
  return match ? { type: match[0], ext, contentType: match[1] } : null
}

/**
 * Video › Scripts' one service: what the page's server functions and the agent's tools call. It keeps no state of its own; every
 * change is one store update, every piece of work an item created first and then queued on the jobs.
 */
export function createScriptsService(deps: ScriptsDeps): ScriptsService {
  const { store, jobs } = deps

  async function load(id: string): Promise<ScriptsSession> {
    const session = await store.session(id)
    if (!session) throw new Error('This script no longer exists.')
    return session
  }

  const journal = (id: string, actor: Actor | undefined, action: string, target: string | null, args: Record<string, unknown>, result: string | null) =>
    deps.journal(id, actor, { action, target, args, result })

  /** The item `itemId` as an input of other work, at the revision it has now. */
  function inputOf(items: readonly ScriptsItem[], itemId: string | null | undefined, as: string): ScriptsItem['inputs'] {
    const item = itemId ? items.find((candidate) => candidate.id === itemId) : null
    return item ? [{ item: item.id, rev: item.rev, as }] : []
  }

  /** Stops the agent's turn on a script that is going away; it can start work, so it goes first. */
  async function forgetAgent(id: string) {
    try { await (await import('~/server/agents/sessions')).agentSessions.forget(SCRIPTS_AGENT, id) } catch { /* no agent turn to stop */ }
  }

  /** Marks an item failed when queuing its work threw, so nothing is left waiting on a job that never started. */
  async function failItem(id: string, itemId: string, error: unknown) {
    const message = error instanceof Error ? error.message : String(error)
    await store.updateItem(id, itemId, (item) => ({ ...item, state: 'failed', error: message })).catch(() => undefined)
  }

  /**
   * Marks failed every item still queued or running with no work behind it in this process, last touched before `before`: a run lost
   * to a restart, or stopped without its record being told. It never fails a read.
   */
  async function settleOrphans(id: string, items: readonly ScriptsItem[], before: number): Promise<ScriptsItem[]> {
    const busy = items.filter((item) => (item.state === 'queued' || item.state === 'running') && item.updatedAt < before)
    if (!busy.length) return [...items]
    const [finisher, stitcher] = await Promise.all([deps.finisher?.().catch(() => null) ?? null, deps.stitcher?.().catch(() => null) ?? null])
    const live = new Set([...jobs.list(), ...(finisher?.list() ?? []), ...(stitcher?.list() ?? [])].filter((job) => job.running).map((job) => job.ownerId))
    const lost = new Set(busy.filter((item) => !live.has(item.id) && !jobs.running(item.id)).map((item) => item.id))
    const settled = await Promise.all(items.map(async (item) => lost.has(item.id)
      ? await store.updateItem(id, item.id, (current) => current.state === 'queued' || current.state === 'running' ? { ...current, state: 'failed', error: INTERRUPTED } : current).catch(() => item)
      : item))
    if (lost.size) await journal(id, undefined, 'items.interrupted', null, { items: [...lost] }, `${lost.size} marked failed`)
    return settled
  }

  /** What a change leaves behind in the queue, once it is saved: a drive started or stopped, a removed shot's takes. A failure here never undoes the change. */
  async function afterChange(id: string, change: ScriptsChange) {
    if (change.type === 'drive.start' || change.type === 'drive.clear' || change.type === 'drive.halt' || change.type === 'drive.resume') {
      const driver = await deps.driver?.().catch(() => null)
      if (change.type === 'drive.start' || change.type === 'drive.resume') driver?.start(id)
      else {
        if (change.type === 'drive.clear') driver?.stop(id)
        // a stopped or halted drive leaves nothing marked as being made that nothing makes
        await settleOrphans(id, await store.items(id), deps.now() - ORPHAN_GRACE_MS).catch(() => undefined)
      }
      return
    }
    if (change.type !== 'shot.remove') return
    try {
      const waiting = (await store.items(id)).filter((item) => item.kind === 'take' && item.for.shot === change.id && (item.state === 'queued' || item.state === 'running'))
      for (const item of waiting) await jobs.cancel(item.id)
    } catch { /* the change is saved */ }
  }

  /** Puts `item` in a drawing's slot (the shots use it as soon as it is drawn) and records the slot's id on the item. */
  async function fillSlot(id: string, item: ScriptsItem, slot: { entity: string; appearance: string; view: DrawingView; side: string | null }): Promise<ScriptsItem> {
    const saved = await store.update(id, (session) => applyChange(session, { type: 'drawing.set', ...slot, item: item.id }, { now: deps.now(), id: deps.id }))
    const drawing = saved.entities.find((entity) => entity.id === slot.entity)?.appearances.find((appearance) => appearance.id === slot.appearance)
      ?.drawings.find((candidate) => candidate.item === item.id)
    return drawing ? await store.updateItem(id, item.id, (current) => ({ ...current, for: { ...current.for, drawing: drawing.id } })) : item
  }

  /**
   * Makes one drawing item and queues its picture: an edit of `source` with `prompt`, or a generation from `prompt`. `made` says how
   * (from words, another view of the front, an edit asked for) and the item keeps the key of the words its look was drawn from, so
   * the page can mark it out of date when the card changes (domain/derive.ts `drawingStale`.
   */
  async function makeDrawing(
    id: string, session: ScriptsSession, slot: { entity: string; appearance: string; view: DrawingView; side: string | null }, mode: 'generate' | 'edit',
    prompt: string, source: ScriptsItem | null, label: string, actor: Actor, made: 'words' | 'view' | 'edit', choice: EngineChoice, extraLoras: readonly LoraChoice[] = [], caption: string | null = null, drawn: { negative?: string; fromWords?: boolean; safe?: boolean } = {},
  ): Promise<ScriptsItem> {
    const seed = randomSeed()
    // the choice's LoRAs first, then the adult ones, one of each name
    const loras = [...choice.loras, ...extraLoras.filter((one) => !choice.loras.some((other) => other.name === one.name))]
    const entity = session.entities.find((one) => one.id === slot.entity)
    const appearance = entity?.appearances.find((one) => one.id === slot.appearance)
    const drawingKey = entity && appearance ? drawingKeyOf(session, entity, appearance, slot.view, slot.side) : null
    const created = await store.createItem(id, {
      kind: 'drawing', state: 'queued', label,
      for: { ...noItemFor(), entity: slot.entity, appearance: slot.appearance, view: slot.view },
      recipe: {
        mode, made, drawingKey, by: actor.by, engine: choice.engine, model: choice.model, prompt, seed, ...(caption ? { caption } : {}), ...(drawn.fromWords ? { tagsFromWords: true } : {}),
      },
      inputs: source ? [{ item: source.id, rev: source.rev, as: 'source' }] : [],
    })
    try {
      const item = await fillSlot(id, created, slot)
      await jobs.draw(store.capture(), id, [{
        item: item.id, mode, prompt, source: source?.id ?? null, references: [], seed, ...(loras.length ? { loras: loras.map(({ name, strength }) => ({ name, strength })) } : {}),
        engine: choice.engine, model: choice.model, ...(choice.textEncoder ? { textEncoder: choice.textEncoder } : {}), ...tuningOf(choice, drawn.negative), ...(drawn.safe ? { safe: true } : {}),
        // counted once made: a character's picture holds exactly one person, anything else nobody
        expected: referenceExpectation(entity?.kind ?? 'object', slot.view),
      }], actor)
      await journal(id, actor, 'drawing.make', item.id, { ...slot, mode }, null)
      return item
    } catch (error) {
      await failItem(id, created.id, error)
      throw error
    }
  }

  /** Whether the workspace allows adult content now (its NSFW setting). */
  const adultNow = async () => await deps.nsfwAllowed?.().catch(() => false) === true

  /** The derivation of every shot, or the one `shotId`; a plain sentence when the shot is gone. */
  function derivedOf(session: ScriptsSession, items: readonly ScriptsItem[], shotId: string, adult: boolean): DerivedShot {
    const derived = deriveScript(session, items, { adult }).get(shotId)
    if (!derived) throw new Error('This shot no longer exists.')
    return derived
  }

  const shotName = (derived: DerivedShot) => derived.shot.name.trim() || `Shot ${derived.sceneNumber}.${derived.number}`

  /** Every input a render or frame reads that is an item, with how the shot uses it. */
  const derivedItems = (derived: DerivedShot): DerivedInput[] => [...derived.references, derived.first, derived.last, ...derived.voices].filter((input): input is DerivedInput => Boolean(input?.item))

  /** One drawing: an edit of the look's front (or wide plate) for another view, else drawn from the entity's own words. */
  async function drawOne(id: string, input: { entity: string; appearance: string; view: DrawingView; side: string | null; instruction?: string | null; caption?: string | null; redraw?: boolean }, actor: Actor): Promise<ScriptsItem> {
    const session = await load(id)
    const medium = mediumOf(session)
    const entity = session.entities.find((candidate) => candidate.id === input.entity)
    if (!entity) throw new Error('This character, object or place no longer exists.')
    const appearance = entity.appearances.find((candidate) => candidate.id === input.appearance)
    if (!appearance) throw new Error(`${entity.name} has no such appearance.`)
    const slot = { entity: entity.id, appearance: appearance.id, view: input.view, side: input.side }
    const items = await store.items(id)
    const readyFront = (look: typeof appearance) => {
      const drawing = look.drawings.find((one) => one.view === baseView(entity.kind) && one.side === null && one.item)
      return items.find((item) => item.id === drawing?.item && item.state === 'ready') ?? null
    }
    const isFront = input.view === baseView(entity.kind) && input.side === null
    const source = isFront ? null : readyFront(appearance)
    // a character's views are turns of its front, never drawn from words: the front comes first
    if (!isFront && !source && entity.kind === 'character') throw new Error(`Draw ${entity.name}'s front first: every other picture of a character is made from it.`)
    const primary = entity.kind === 'character' ? entity.appearances[0]! : appearance
    const primaryFront = readyFront(primary)
    if (isFront && appearance !== primary && !primaryFront) throw new Error(`Draw ${entity.name}'s front first: every other picture of a character is made from it.`)
    const sideName = input.side ? nameOf(session, input.side) : null
    const label = `${entity.name}, ${input.view}${sideName ? ` (${sideName})` : ''}`
    // a character's own drawings show the body and natural hair: words naming what it wears in the story (a wig, a dress) are dropped
    const worn = wornWords(session, entity.id)
    const words = withoutWorn(input.instruction?.trim() ?? '', worn).text
    const body = bodyOf(entity, adultOf(session, await adultNow()))
    // the first drawing runs on the entity's drawing engine (the adult one for a bare reference), another view on its edit engine;
    // the job is resolved with the workspace's defaults and every LoRA left on its page at the page's strength, as the page shows it;
    // a character not stated to be an adult is drawn on the engine's standard text encoder with no LoRAs at all
    const standard = needsStandardTools(session, [entity.id])
    // a front made from another picture of the character: another appearance's front from the first's, or words given for a front
    // it already has (only a deliberate redraw makes it from words again)
    const asked = input.caption?.trim() || null
    const editedFront = isFront && entity.kind === 'character' && (appearance !== primary || (!input.redraw && !!primaryFront && !!(asked || words)))
    const choice = safeChoice(await jobChoice(session, source || editedFront ? 'edit' : body === 'bare' ? 'bare' : 'draw', entity), standard)
    const editChoice = source || editedFront ? choice : safeChoice(await jobChoice(session, 'edit', entity), standard)
    const edit = editStyleOf(choice.engine)
    const style = medium
    // the script's adult picture LoRAs apply where they are for (the edit engine's), their trigger words first
    const adultLoras = drawingAdultLoras(session, body, editChoice.engine === choice.engine, entity)
    const triggers = triggerWords(adultLoras)
    const lead = (text: string) => triggers.length ? `${triggers.join(', ')}. ${text}` : text
    if (source) {
      // another view is always the turn of the front in its own words; words given with it are added, never put in its place
      const prompt = viewInstruction(input.view, entity.kind, { side: sideName, edit, style, body })
      return await makeDrawing(id, session, slot, 'edit', lead(words ? `${prompt} ${words}` : prompt), source, label, actor, 'view', choice, adultLoras, null, { safe: standard })
    }
    if (editedFront) {
      const from = primaryFront!
      const lookWords = appearance === primary ? '' : [appearance.label.trim(), withoutWorn(appearance.description.trim(), worn).text].filter((part) => part && !/^as written$/i.test(part)).join(': ')
      const change = [lookWords ? `The same person, now ${lowerFirst(lookWords)}` : '', withoutWorn(asked ?? '', worn).text, words].filter(Boolean).join(' ') || 'The same person'
      const prompt = editInstruction(`${change}. The same face, body, skin and neutral standing pose, the full body on the same plain light grey background`, entity.kind, { edit, style: medium })
      return await makeDrawing(id, session, slot, 'edit', lead(prompt), from, label, actor, 'edit', choice, adultLoras, null, { safe: standard })
    }
    // Bit's own caption is the front's whole prompt in place of the app's template (the trigger words still lead); one that names
    // something the character wears in the story is not used: the template draws the body from the card instead
    const caption = asked && !withoutWorn(asked, worn).dropped ? asked : null
    // a caption keeps the body rule: its body words, the one-person plain-background sentence and the body's negative are always added
    if (caption) {
      const told = captionPrompt(session, entity.id, caption, input.view, body)
      return await makeDrawing(id, session, slot, 'generate', lead(told.prompt), null, label, actor, 'words', choice, adultLoras, caption, { negative: told.negative, safe: standard })
    }
    const drawn = drawingPrompt(session, entity.id, appearance.id, input.view, input.side, { body, style: await drawPromptStyle(choice) })
    return await makeDrawing(id, session, slot, 'generate', lead(words ? `${drawn.prompt} ${words}` : drawn.prompt), null, label, actor, 'words', choice, adultLoras, null, { negative: drawn.negative, fromWords: drawn.fromWords, safe: standard })
  }

  return {
    list: () => store.sessions(),

    async view(id) {
      const session = await store.session(id)
      if (!session) return null
      const [stored, catalog, finisher, stitcher, adultContent] = await Promise.all([
        store.items(id), deps.catalog().catch(() => null), deps.finisher?.().catch(() => null) ?? Promise.resolve(null), deps.stitcher?.().catch(() => null) ?? Promise.resolve(null),
        deps.nsfwAllowed?.().catch(() => false) ?? Promise.resolve(false),
      ])
      // an item marked as being made with no work behind it in this process (the work registry outlives hot reloads) is lost, whatever
      // its age, once it is past the moment its work is being registered
      const items = await settleOrphans(id, stored, deps.now() - ORPHAN_VIEW_MS).catch(() => stored)
      const owned = new Set(items.map((item) => item.id))
      const live = [...jobs.list(), ...(finisher?.list() ?? []), ...(stitcher?.list() ?? [])]
      return { session, items, jobs: live.filter((job) => owned.has(job.ownerId)), presets: presetsOf(catalog), adultContent }
    },

    async create(input, actor) {
      const catalog = await deps.catalog().catch(() => null)
      const presets = presetsOf(catalog)
      const preset = input.preset ?? defaultPreset(presets)
      if (input.preset !== undefined && presets.length && !presets.some((one) => one.id === input.preset)) {
        throw new Error(`There is no take preset "${input.preset}": the presets are ${presets.map((one) => one.label).join(', ')}.`)
      }
      const canvasWrong = input.canvas ? canvasProblem(input.canvas) : null
      if (canvasWrong) throw new Error(canvasWrong)
      const engines = catalog?.engines ?? []
      const imageEngine = IMAGE_ENGINES.find((one) => engines.some((engine) => engine.id === one)) ?? FALLBACK_IMAGE_ENGINE
      const editEngine = EDIT_ENGINES.find((one) => engines.some((engine) => engine.id === one && 'workflows' in engine && !!(engine.workflows as Record<string, unknown> | undefined)?.edit)) ?? FALLBACK_EDIT_ENGINE
      const made = newSession({ id: deps.id(), name: input.name.trim() || 'Untitled script', now: deps.now(), preset, imageEngine, editEngine, flow: input.flow ?? 'continuous' })
      const created = await store.create(input.canvas ? { ...made, settings: { ...made.settings, canvas: { width: input.canvas.width, height: input.canvas.height } } } : made)
      await journal(created.id, actor, 'session.create', created.id, { name: created.name, preset, canvas: `${created.settings.canvas.width}x${created.settings.canvas.height}` }, null)
      return created
    },

    async remove(id) {
      // the drive and the agent first, then the work, so nothing writes into the script once it is gone
      await (await deps.driver?.().catch(() => null))?.stop(id)
      await forgetAgent(id)
      await jobs.cancelSession(id)
      await store.remove(id)
      clearAgentFocus(SCRIPTS_SUBJECT, id)
    },

    async change(id, change, actor) {
      const { maxFrames } = await videoLimits()
      const saved = await store.update(id, (session) => applyChange(session, change, { now: deps.now(), id: deps.id, maxFrames }))
      await afterChange(id, change)
      const { type, ...rest } = change
      await journal(id, actor, 'session.change', changeTarget(change), { type, ...rest }, `revision ${saved.revision}`)
      return saved
    },

    async changes(id, changes, actor) {
      const { maxFrames } = await videoLimits()
      const saved = await store.update(id, (session) => applyChanges(session, changes, { now: deps.now(), id: deps.id, maxFrames }))
      for (const change of changes) await afterChange(id, change)
      await journal(id, actor, 'session.changes', null, { changes: changes.map((change) => change.type) }, `revision ${saved.revision}`)
      return saved
    },

    draw: (id, input, actor) => drawOne(id, input, actor),

    async drawSheet(id, input, actor) {
      const [session, items] = await Promise.all([load(id), store.items(id)])
      const entity = session.entities.find((candidate) => candidate.id === input.entity)
      if (!entity) throw new Error('This character, object or place no longer exists.')
      const appearance = entity.appearances.find((candidate) => candidate.id === input.appearance) ?? entity.appearances[0]
      if (!appearance) throw new Error(`${entity.name} has no look to draw.`)
      const byId = new Map(items.map((item) => [item.id, item]))
      // a drawing is there when it is ready or still being made; a failed or removed one is drawn again
      const has = (view: DrawingView, side: string | null) => appearance.drawings.some((drawing) => drawing.view === view && drawing.side === side && drawing.item
        && ['ready', 'queued', 'running'].includes(byId.get(drawing.item)?.state ?? ''))
      const slots = sheetSlots(session, entity).filter((slot) => !has(slot.view, slot.side))
      const base = baseView(entity.kind)
      const baseDrawing = appearance.drawings.find((drawing) => drawing.view === base && drawing.side === null && drawing.item)
      const baseItem = baseDrawing?.item ? byId.get(baseDrawing.item) : undefined
      const rest = slots.filter((slot) => !(slot.view === base && slot.side === null))
      const drawRest = async () => {
        const made: ScriptsItem[] = []
        for (const slot of rest) made.push(await drawOne(id, { entity: entity.id, appearance: appearance.id, view: slot.view, side: slot.side }, actor))
        return made
      }
      if (baseItem?.state === 'ready') return await drawRest()
      // the front first; the other views follow once it is drawn, as edits of it
      const front = baseItem && (baseItem.state === 'queued' || baseItem.state === 'running')
        ? baseItem
        : await drawOne(id, { entity: entity.id, appearance: appearance.id, view: base, side: null, caption: input.caption ?? null }, actor)
      if (rest.length) {
        void jobs.whenDone(front.id).then(async () => {
          if ((await store.item(id, front.id))?.state === 'ready') await drawRest()
        }).catch(() => undefined)
      }
      return front === baseItem ? [] : [front]
    },

    async editDrawing(id, input, actor) {
      const [session, source] = await Promise.all([load(id), store.item(id, input.item)])
      if (!source) throw new Error('This picture no longer exists.')
      const entity = session.entities.find((candidate) => candidate.id === source.for.entity)
      const drawing = entity?.appearances.find((candidate) => candidate.id === source.for.appearance)?.drawings.find((candidate) => candidate.id === source.for.drawing)
      if (!entity || !source.for.appearance || !drawing) throw new Error('This picture is not a drawing in the World.')
      const instruction = input.instruction.trim()
      if (!instruction) throw new Error('Say what to change in the drawing.')
      const slot = { entity: entity.id, appearance: source.for.appearance, view: drawing.view, side: drawing.side }
      const standard = needsStandardTools(session, [entity.id])
      const choice = safeChoice(await jobChoice(session, 'edit', entity), standard)
      const prompt = editInstruction(instruction, entity.kind, { edit: editStyleOf(choice.engine), style: mediumOf(session) })
      // an edit of a bare drawing keeps the script's adult picture LoRAs (edits run on the edit engine they are for)
      const adultLoras = standard ? [] : drawingAdultLoras(session, bodyOf(entity, adultOf(session, await adultNow())), true, entity)
      const triggers = triggerWords(adultLoras)
      return await makeDrawing(id, session, slot, 'edit', triggers.length ? `${triggers.join(', ')}. ${prompt}` : prompt, source, `${entity.name}, ${drawing.view}`, actor, 'edit', choice, adultLoras, null, { safe: standard })
    },

    async dressLook(id, input, actor) {
      const [session, items] = await Promise.all([load(id), store.items(id)])
      const medium = mediumOf(session)
      const derived = derivedOf(session, items, input.shot, await adultNow())
      const look = derived.looks.find((one) => one.set === input.set)
      if (!look) throw new Error('This shot no longer shows that look.')
      const made = items.find((item) => item.kind === 'drawing' && dressedOf(item)?.key === look.key && ['ready', 'queued', 'running'].includes(item.state))
      if (made) return made
      const entity = session.entities.find((one) => one.id === look.entity)
      // one picture in: the look it is dressed from, the appearance's front, or (another view) the look's own front
      const source = look.source ? items.find((item) => item.id === look.source && item.state === 'ready') : undefined
      if (!entity || !source) throw new Error(`${entity?.name ?? 'This character'}'s look is made from ${look.view !== 'front' ? 'its front' : look.from ? 'the look before it' : 'their front'}, which is not drawn yet.`)
      // the character's own edit job; a look of someone not stated to be an adult runs on the safe path
      const standard = needsStandardTools(session, [entity.id])
      const choice = safeChoice(await jobChoice(session, 'edit', entity), standard)
      const edit = editStyleOf(choice.engine)
      const prompt = look.view === 'front'
        ? lookInstruction(session, entity.name, look.from?.wearing ?? null, look.wearing, { edit, medium })
        : viewInstruction(look.view, 'character', { edit, style: medium })
      const names = look.wearing.map((worn) => nameOf(session, worn))
      const seed = randomSeed()
      const dressed = { entity: look.entity, appearance: look.appearance, view: look.view, wearing: look.wearing, from: look.view === 'front' ? look.from?.wearing ?? null : look.wearing, set: look.set, key: look.key }
      const item = await store.createItem(id, {
        kind: 'drawing', state: 'queued', label: `${entity.name} in ${names.join(', ')}${look.view === 'front' ? '' : `, ${look.view}`}`,
        for: { ...noItemFor(), entity: entity.id, appearance: look.appearance, view: look.view },
        recipe: { mode: 'edit', made: 'dressed', dressed, by: actor.by, engine: choice.engine, model: choice.model, prompt, seed },
        inputs: [{ item: source.id, rev: source.rev, as: 'source' }],
      })
      try {
        await jobs.draw(store.capture(), id, [{
          item: item.id, mode: 'edit', prompt, source: source.id, references: [], seed,
          ...(choice.loras.length ? { loras: choice.loras.map(({ name, strength }) => ({ name, strength })) } : {}),
          engine: choice.engine, model: choice.model, ...(choice.textEncoder ? { textEncoder: choice.textEncoder } : {}), ...tuningOf(choice), ...(standard ? { safe: true } : {}),
          expected: referenceExpectation('character', look.view),
        }], actor)
      } catch (error) {
        await failItem(id, item.id, error)
        throw error
      }
      await journal(id, actor, 'look.dress', item.id, { entity: entity.id, wearing: look.wearing, view: look.view }, null)
      return item
    },

    async composeFrame(id, input, actor) {
      const [session, items] = await Promise.all([load(id), store.items(id)])
      mediumOf(session)
      const derived = derivedOf(session, items, input.shot, await adultNow())
      // a frame showing anyone not stated to be an adult runs on the standard text encoder with no LoRAs at all
      const shownIds = [...Object.values(input.role === 'first' ? derived.states.start : derived.states.end).filter((state) => state.present).map((state) => state.entity), ...(input.entities ?? [])]
      const standard = needsStandardTools(session, shownIds)
      const choice = safeChoice(await jobChoice(session, 'edit'), standard)
      // Bit's caption is the frame's whole instruction
      const caption = input.caption?.trim() || null
      const own = caption ?? input.instruction ?? null
      const plan = frameInstruction(session, derived, input.role, { entities: input.entities ?? null, instruction: own, edit: editStyleOf(choice.engine) })
      if (plan.undrawn.length && !own?.trim()) {
        const names = plan.undrawn.map((one) => nameOf(session, one))
        throw new Error(`${names.join(' and ')} ${names.length > 1 ? 'have' : 'has'} no drawing yet, or no dressed look in what they wear here, so the picture would invent how they look: draw them first (the drive makes the dressed looks), or set them off screen in the scene's start if they are heard and not seen.`)
      }
      const seed = randomSeed()
      const usedIds = [plan.base, ...plan.references]
      const item = await store.createItem(id, {
        kind: 'frame', state: 'queued', label: `${shotName(derived)}, ${input.role} frame`,
        for: { ...noItemFor(), shot: derived.shot.id, role: input.role },
        recipe: {
          engine: choice.engine, instruction: plan.instruction, seed, by: actor.by, ...(own?.trim() ? { own: own.trim() } : {}), ...(caption ? { caption } : {}),
          // what it is composed from, so the page and the drive can tell when the shot has changed since
          frameKey: frameKeyOf(session, items, derived, input.role, own?.trim() || null),
        },
        inputs: usedIds.flatMap((used, at) => inputOf(items, used?.split('#')[0], at === 0 && plan.base ? 'base' : 'reference')),
        key: derived.key,
      })
      try {
        await jobs.frame(store.capture(), id, [{
          item: item.id, shot: derived.shot.id, role: input.role, instruction: plan.instruction, base: plan.base, references: plan.references, seed, reframe: plan.reframe,
          // counted once made: the people its state and framing can show
          expected: frameExpectation(session, derived, input.role),
          // the editing job's LoRAs first, then the shot's own, one of each name
          loras: standard ? [] : [...choice.loras, ...derived.loras.picture.filter((one) => !choice.loras.some((other) => other.name === one.name))].map(({ name, strength }) => ({ name, strength })),
          engine: choice.engine, model: choice.model, ...(choice.textEncoder ? { textEncoder: choice.textEncoder } : {}), ...tuningOf(choice), ...(standard ? { safe: true } : {}),
        }], actor)
      } catch (error) {
        await failItem(id, item.id, error)
        throw error
      }
      await journal(id, actor, 'frame.compose', item.id, { shot: derived.shot.id, role: input.role }, null)
      return item
    },

    async render(id, input, actor) {
      if (input.shots.length === 0 || input.shots.length > MAX_SHOTS) throw new Error(`Choose between 1 and ${MAX_SHOTS} shots to render.`)
      const takes = Math.min(MAX_TAKES, Math.max(1, Math.round(input.takes ?? 1)))
      const [session, items] = await Promise.all([load(id), store.items(id)])
      const all = deriveScript(session, items, { adult: await adultNow() })
      const order = [...all.values()]
      const requested = new Set(input.shots)
      // every shot is checked before anything is made, so a refusal leaves nothing behind
      const chosen = [...new Set(input.shots)].map((shotId) => {
        const derived = all.get(shotId)
        if (!derived) throw new Error('This shot no longer exists.')
        if (!derived.ready) {
          const reasons = [...derived.problems.filter((problem) => problem.level === 'error').map((problem) => problem.message), ...derivedItems(derived).map((used) => used.problem ?? ''), ...[derived.first, derived.last, ...derived.references].filter((used) => used && !used.item).map((used) => used?.problem ?? '')]
          // a continued shot waiting only on the take before it (queued, running, or rendered in this same request) is queued behind it
          const at = order.indexOf(derived)
          const before = at > 0 && order[at - 1]!.scene.id === derived.scene.id ? order[at - 1]! : null
          const waitingOnly = derived.continuation === null && before !== null && continuesOf(session, derived.shot, before.shot) && !derived.shot.pins.first
            && !!derived.first?.problem && reasons.filter((reason) => reason.trim() && reason !== derived.first?.problem).length === 0
            && (requested.has(before.shot.id) || items.some((item) => item.kind === 'take' && item.for.shot === before.shot.id && (item.state === 'queued' || item.state === 'running')))
          if (!waitingOnly) throw new Error(`${shotName(derived)} is not ready to render: ${sentence(reasons) || 'its drawings are not all drawn yet.'}`)
        }
        return derived
      }).sort((a, b) => order.indexOf(a) - order.indexOf(b))
      const made: ScriptsItem[] = []
      for (const derived of chosen) {
        const inputs = derivedItems(derived).flatMap((used) => inputOf(items, used.item, used.role))
        const work: { item: string; shot: string; seed: number }[] = []
        for (let take = 1; take <= takes; take++) {
          const seed = randomSeed()
          const item = await store.createItem(id, {
            kind: 'take', state: 'queued', label: takes > 1 ? `${shotName(derived)}, take ${take}` : `${shotName(derived)}, take`,
            for: { ...noItemFor(), shot: derived.shot.id },
            recipe: { preset: session.settings.preset, seed, prompt: derived.prompt, by: actor.by },
            inputs, key: derived.key, basis: basisOf(session, items, derived),
          })
          made.push(item)
          work.push({ item: item.id, shot: derived.shot.id, seed })
        }
        try {
          await jobs.render(store.capture(), id, work, actor)
        } catch (error) {
          for (const entry of work) await failItem(id, entry.item, error)
          throw error
        }
      }
      await journal(id, actor, 'shot.render', null, { shots: chosen.map((derived) => derived.shot.id), takes }, `${made.length} takes queued`)
      return made
    },

    async finish(id, input, actor) {
      await load(id)
      const finisher = await deps.finisher?.()
      if (!finisher) throw new Error('Takes cannot be finished here.')
      const item = await finisher.finish(store.capture(), id, input.take, input.op, actor)
      await journal(id, actor, 'take.finish', item.id, { take: input.take, op: input.op }, null)
      return item
    },

    async stitch(id, input, actor) {
      await load(id)
      const stitcher = await deps.stitcher?.()
      if (!stitcher) throw new Error('Takes cannot be stitched here.')
      const item = await stitcher.stitch(store.capture(), id, input, actor)
      await journal(id, actor, 'film.stitch', item.id, { ...input }, null)
      return item
    },

    async newChoices() {
      const presets = presetsOf(await deps.catalog().catch(() => null))
      return { presets, preset: defaultPreset(presets), canvas: { ...CANVAS } }
    },

    async stopAll(id, actor) {
      const session = await load(id)
      // the drive first, saved, and its loop stopped: nothing it would do next can start behind the stop
      if (session.drive) await store.update(id, (current) => applyChange(current, { type: 'drive.clear' }, { now: deps.now(), id: deps.id }))
      const driver = await deps.driver?.().catch(() => null)
      driver?.stop(id)
      // then Bit: his turn and every request waiting (a stopped turn with no drive leaves the script alone)
      await deps.stopAgent?.(id).catch(() => undefined)
      // then the work: every piece queued or running, wherever it runs
      const busy = (await store.items(id)).filter((item) => item.state === 'queued' || item.state === 'running')
      const [finisher, stitcher] = await Promise.all([deps.finisher?.().catch(() => null) ?? null, deps.stitcher?.().catch(() => null) ?? null])
      await jobs.cancelSession(id).catch(() => undefined)
      for (const item of busy) {
        await jobs.cancel(item.id).catch(() => undefined)
        await finisher?.cancel(item.id).catch(() => undefined)
        await stitcher?.cancel(item.id).catch(() => undefined)
      }
      // anything still marked as being made has nothing behind it now: it is stopped too
      const ids = new Set(busy.map((item) => item.id))
      for (const item of await store.items(id)) {
        if (!ids.has(item.id) || (item.state !== 'queued' && item.state !== 'running')) continue
        await store.updateItem(id, item.id, (current) => current.state === 'queued' || current.state === 'running' ? { ...current, state: current.media ? 'ready' : 'cancelled', error: null } : current).catch(() => undefined)
      }
      await journal(id, actor, 'drive.stop', null, { drive: Boolean(session.drive) }, `${busy.length} stopped`)
      return { stopped: busy.length, drive: Boolean(session.drive) }
    },

    async cancel(id, itemId) {
      await jobs.cancel(itemId)
      await (await deps.finisher?.().catch(() => null))?.cancel(itemId).catch(() => undefined)
      await (await deps.stitcher?.().catch(() => null))?.cancel(itemId).catch(() => undefined)
      await journal(id, undefined, 'queue.cancel', itemId, {}, null)
    },

    async removeItem(id, itemId) {
      await jobs.cancel(itemId)
      // whatever held the item lets go of it first, so no slot or choice points at a file that is gone
      const session = await load(id)
      const changes: ScriptsChange[] = []
      for (const entity of session.entities) {
        for (const appearance of entity.appearances) {
          for (const drawing of appearance.drawings.filter((candidate) => candidate.item === itemId)) {
            changes.push({ type: 'drawing.set', entity: entity.id, appearance: appearance.id, view: drawing.view, side: drawing.side, item: null })
          }
        }
      }
      for (const shot of session.shots.filter((candidate) => candidate.chosenTake === itemId)) changes.push({ type: 'shot.choose', id: shot.id, take: null })
      if (changes.length > 0) await store.update(id, (current) => applyChanges(current, changes, { now: deps.now(), id: deps.id }))
      await store.removeItem(id, itemId)
      await journal(id, undefined, 'item.remove', itemId, {}, null)
    },

    async importFiles(id, files, target, actor) {
      await load(id)
      const made: ScriptsItem[] = []
      for (const file of files) {
        const kind = classify(file)
        if (!kind) throw new Error(`"${file.name}" is not a picture, video or audio file Scripts takes (png, jpg, webp, mp4, webm, mov, mkv, wav, mp3, flac, ogg, m4a).`)
        const label = (file.name.replace(/\.[^.]+$/, '') || file.name).slice(0, 120)
        const created = await store.createItem(id, { kind: 'upload', state: 'running', label, for: target ?? noItemFor() })
        try {
          const size = kind.ext === 'png' && isCompletePng(file.bytes) ? pngSize(file.bytes) : null
          let item = await store.saveItemMedia(id, created.id, file.bytes, {
            type: kind.type, ext: kind.ext, contentType: kind.contentType, ...(size ? { width: size.width, height: size.height } : {}),
          })
          if (target?.entity && target.appearance && target.view && kind.type === 'image') {
            const session = await load(id)
            const drawing = session.entities.find((entity) => entity.id === target.entity)?.appearances.find((appearance) => appearance.id === target.appearance)
              ?.drawings.find((candidate) => candidate.id === target.drawing)
            item = await fillSlot(id, item, { entity: target.entity, appearance: target.appearance, view: target.view, side: drawing?.side ?? null })
          }
          // a sound dropped on a character is its voice; a picture dropped on a shot's first or last frame is pinned there
          const ctx = { now: deps.now(), id: deps.id }
          if (target?.entity && !target.appearance && kind.type === 'audio') {
            const entity = target.entity
            await store.update(id, (session) => applyChange(session, { type: 'entity.update', id: entity, patch: { voiceItem: item.id } }, ctx))
          }
          const role = target?.role
          if (target?.shot && (role === 'first' || role === 'last') && kind.type === 'image') {
            const shotId = target.shot
            await store.update(id, (session) => {
              const shot = session.shots.find((one) => one.id === shotId)
              return shot ? applyChange(session, { type: 'shot.update', id: shotId, patch: { pins: { ...shot.pins, [role]: item.id } } }, ctx) : session
            })
          }
          made.push(item)
        } catch (error) {
          await store.removeItem(id, created.id).catch(() => undefined)
          throw error
        }
      }
      await journal(id, actor, 'pool.import', null, { files: files.map((file) => file.name) }, made.map((item) => item.id).join(', '))
      return made
    },

    setFocus(id, focus) {
      setAgentFocus(SCRIPTS_SUBJECT, id, focus)
    },

    async note(id, text, actor) {
      await journal(id, actor, 'drive.note', null, {}, text.slice(0, 2000))
    },
  }
}

/** The service on the real store, jobs and engine catalog. */
export function defaultScriptsDeps(store: ScriptsStore, jobs: ScriptsJobs): ScriptsDeps {
  const now = () => Date.now()
  return {
    store, jobs,
    catalog: async () => (await import('~/server/catalog/store')).readCatalog(),
    journal: async (sessionId, actor, entry) => {
      try {
        await store.appendJournal(sessionId, {
          at: now(), by: actor?.by ?? 'user', turn: actor?.by === 'agent' ? actor.turn : null, area: actor?.by === 'user' ? actor.area : null,
          action: entry.action, target: entry.target, args: plainArgs(entry.args), result: entry.result,
        })
      } catch { /* the action is done; only its line is missing */ }
    },
    now,
    id: () => uuidv7(),
    nsfwAllowed: async () => (await (await import('~/server/models-policy/policy')).modelPolicy()).nsfwAllowed,
    finisher: async () => (await import('./finish')).scriptsFinisher,
    stitcher: async () => (await import('./stitch')).scriptsStitcher,
    driver: async () => (await import('./driver')).scriptsDriver,
    stopAgent: async (id) => {
      const [{ agentSessions }, { agentSessionId }] = await Promise.all([import('~/server/agents/sessions'), import('~/lib/agents/catalog')])
      await agentSessions.cancel(agentSessionId(SCRIPTS_AGENT, id))
    },
  }
}
