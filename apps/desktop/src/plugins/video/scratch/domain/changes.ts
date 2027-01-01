import { H3_FAST_EDGE, H3_FPS, H3_LIMITS, H3_SECONDS, h3Canvas, h3FitSize, h3Frames } from '~/lib/video/h3'
import type { H3Control, H3Speaker, H3Words } from '~/lib/video/types'
import type { ScratchChange, ScratchLook, ScratchMusic, ScratchParts, ScratchRow, ScratchRowMedia, ScratchSession, ScratchVideo } from '../contracts/types'
import { emptyParts } from './defaults'
import { newRow } from './rows'

/**
 * Applies one change to a session (what the page's controls and Bit's tools send): merges it, checks its bounds and keeps the
 * draft consistent with the clip's length. Pure; the store raises the revision and the time. A change that is out of bounds
 * throws a sentence the page and Bit show as it is; a length or size is snapped to what H3 renders instead (the grid, the
 * canvas rules), never refused.
 */
export type ChangeContext = {
  /** The first frame's size, for the `auto` aspect. */
  picture?: { width: number; height: number } | null
  /** `policies.video.scratch.variationsMax`. */
  variationsMax?: number
  /** The most frames the video engine's card runs well (`videoLimits()`); a longer length lands on it. */
  maxFrames?: number
}

const DEFAULT_VARIATIONS_MAX = 4
const LORAS_MAX = 8

const fail = (message: string): never => { throw new Error(message) }
const finite = (value: unknown, what: string): number => typeof value === 'number' && Number.isFinite(value) ? value : fail(`${what} must be a number.`)
const within = (value: number, min: number, max: number, what: string): number => value >= min && value <= max ? value : fail(`${what} must be between ${min} and ${max}.`)
const whole = (value: number, min: number, max: number, what: string): number => Number.isInteger(value) ? within(value, min, max, what) : fail(`${what} must be a whole number.`)
const round2 = (value: number) => Math.round(value * 100) / 100

/** A length on H3's frame grid (17k+5 frames at 24 fps), within 4–15 s and the card's `maxFrames`. */
export const snapSeconds = (seconds: number, maxFrames?: number): number => round2(h3Frames(finite(seconds, 'The length'), maxFrames) / H3_FPS)

/** The long edge a canvas choice draws: Fast is 1216, anything else (Full, or a session from before the choice) H3's own 1344. */
const longEdgeOf = (edge: ScratchVideo['edge']): number | null => edge === 'fast' ? H3_FAST_EDGE : null

function loras(list: { name: string; strength: number }[] | undefined, what: string) {
  const found = (list ?? []).map((lora) => ({ name: String(lora.name ?? '').trim(), strength: within(finite(lora.strength, `A ${what} LoRA's strength`), -2, 2, `A ${what} LoRA's strength`) }))
  if (found.some((lora) => !lora.name)) fail(`A ${what} LoRA needs a name.`)
  if (found.length > LORAS_MAX) fail(`At most ${LORAS_MAX} ${what} LoRAs.`)
  return [...new Map(found.map((lora) => [lora.name, lora])).values()]
}

/** A LoRA stack (H3's, the pictures', the edits'): a strength of null follows the LoRA's page recommendation (else 1); a number is the user's. */
function pageLoras(list: { name: string; strength: number | null }[] | undefined, what: string) {
  const set = (list ?? []).filter((lora) => lora.strength !== null) as { name: string; strength: number }[]
  const checked = new Map(loras(set, what).map((lora) => [lora.name, lora.strength]))
  const found = (list ?? []).map((lora) => ({ name: String(lora.name ?? '').trim(), strength: lora.strength === null ? null : checked.get(String(lora.name ?? '').trim()) ?? null }))
  if (found.some((lora) => !lora.name)) fail(`A ${what} LoRA needs a name.`)
  if (found.length > LORAS_MAX) fail(`At most ${LORAS_MAX} ${what} LoRAs.`)
  return [...new Map(found.map((lora) => [lora.name, lora])).values()]
}

/** A checkpoint's loader name: trimmed text up to 300 characters, or null for the engine's own (a mode's model, the music engine's default). */
function loaderName(value: string | null, what: string): string | null {
  const name = (value ?? '').trim()
  if (name.length > 300) fail(`${what} is too long: a loader name is at most 300 characters.`)
  return name || null
}

function video(current: ScratchVideo, patch: Partial<ScratchVideo>, context: ChangeContext): ScratchVideo {
  const next: ScratchVideo = { ...current }
  if (patch.mode !== undefined) next.mode = patch.mode.trim() || fail('Name the mode.')
  if (patch.steps !== undefined) next.steps = patch.steps === null ? null : whole(finite(patch.steps, 'Steps'), 1, 100, 'Steps')
  if (patch.sampler !== undefined) next.sampler = patch.sampler?.trim() || null
  if (patch.scheduler !== undefined) next.scheduler = patch.scheduler?.trim() || null
  if (patch.shift !== undefined) {
    next.shift = patch.shift === null ? null : {
      video: within(finite(patch.shift.video, 'The video shift'), 0, 30, 'The video shift'), audio: within(finite(patch.shift.audio, 'The audio shift'), 0, 30, 'The audio shift'),
    }
  }
  if (patch.attention !== undefined) next.attention = patch.attention
  if (patch.sparse !== undefined) {
    next.sparse = patch.sparse && {
      ...patch.sparse, value: within(finite(patch.sparse.value, 'The sparse attention value'), 0, 100, 'The sparse attention value'),
      start: within(finite(patch.sparse.start, 'The sparse attention start'), 0, 1, 'The sparse attention start'), end: within(finite(patch.sparse.end, 'The sparse attention end'), 0, 1, 'The sparse attention end'),
    }
  }
  if (patch.refDetail !== undefined) next.refDetail = patch.refDetail
  if (patch.sound !== undefined) next.sound = patch.sound === null ? undefined : { pass: (['auto', 'on', 'off'] as const).includes(patch.sound.pass) ? patch.sound.pass : 'auto', steps: Math.min(50, Math.max(1, Math.round(Number(patch.sound.steps) || 8))), denoise: Math.min(1, Math.max(0.05, Number(patch.sound.denoise) || 0.7)) }
  if (patch.loras !== undefined) next.loras = pageLoras(patch.loras, 'video')
  if (patch.seconds !== undefined) next.seconds = snapSeconds(patch.seconds, context.maxFrames)
  if (patch.seed !== undefined) next.seed = patch.seed === null ? null : whole(finite(patch.seed, 'The seed'), 0, Number.MAX_SAFE_INTEGER, 'The seed')
  if (patch.checkpoints !== undefined) {
    next.checkpoints = {
      frames: patch.checkpoints.frames !== undefined ? loaderName(patch.checkpoints.frames, 'The first/last-frame checkpoint') : current.checkpoints.frames,
      references: patch.checkpoints.references !== undefined ? loaderName(patch.checkpoints.references, 'The reference checkpoint') : current.checkpoints.references,
    }
  }
  if (patch.variations !== undefined) {
    const max = context.variationsMax ?? DEFAULT_VARIATIONS_MAX
    next.variations = whole(finite(patch.variations, 'Takes per Render'), 1, max, 'Takes per Render')
  }
  // an aspect makes the canvas; a size of its own is a custom canvas (snapped to 32 and the pixel cap); both: the aspect names the size
  if (patch.edge !== undefined) next.edge = patch.edge === 'fast' ? 'fast' : 'full'
  if (patch.aspect !== undefined && patch.aspect !== 'custom') {
    next.aspect = patch.aspect
    next.size = h3Canvas(patch.aspect, context.picture, longEdgeOf(next.edge))
  } else if (patch.size !== undefined) {
    next.aspect = 'custom'
    next.size = h3FitSize({ width: finite(patch.size.width, 'The width'), height: finite(patch.size.height, 'The height') })
  } else if (patch.aspect === 'custom') {
    next.aspect = 'custom'
  } else if (patch.edge !== undefined && next.aspect !== 'custom') {
    next.size = h3Canvas(next.aspect, context.picture, longEdgeOf(next.edge))
  }
  return next
}

/** The song setup: the music checkpoint (null: the engine's own), steps 1–100 and guidance 0–20 (null: the engine's). */
function music(current: ScratchMusic, patch: Partial<ScratchMusic>): ScratchMusic {
  const next = { ...current }
  if (patch.model !== undefined) next.model = loaderName(patch.model, 'The music checkpoint')
  if (patch.steps !== undefined) next.steps = patch.steps === null ? null : whole(finite(patch.steps, 'Music steps'), 1, 100, 'Music steps')
  if (patch.cfg !== undefined) next.cfg = patch.cfg === null ? null : within(finite(patch.cfg, 'The music guidance'), 0, 20, 'The music guidance')
  return next
}

/** A control with its numbers kept within 0–2 (strength) and 0–1 (the share of steps it acts on). */
function control(value: H3Control | null): H3Control | null {
  if (!value) return null
  const start = within(finite(value.start, 'The control start'), 0, 1, 'The control start')
  const end = within(finite(value.end, 'The control end'), 0, 1, 'The control end')
  if (start > end) fail('The control must start before it ends.')
  return { ...value, strength: within(finite(value.strength, 'The control strength'), 0, 2, 'The control strength'), start, end }
}

/** Parts as the draft keeps them: guides in time order within the clip, the counts H3 takes, the audio clip inside the clip. */
export function normalizeParts(parts: ScratchParts, seconds: number): ScratchParts {
  if (parts.guides.length > H3_LIMITS.guides) fail(`A clip takes at most ${H3_LIMITS.guides} guide pictures.`)
  if (parts.pictures.length > H3_LIMITS.pictures) fail(`A clip takes at most ${H3_LIMITS.pictures} reference pictures.`)
  if (parts.videos.length > H3_LIMITS.videos) fail(`A clip takes at most ${H3_LIMITS.videos} reference videos.`)
  if (parts.audios.length > H3_LIMITS.audios) fail(`A clip takes at most ${H3_LIMITS.audios} reference audio clips.`)
  if (parts.pictures.length + parts.videos.length + parts.audios.length > H3_LIMITS.files) fail(`A clip takes at most ${H3_LIMITS.files} reference files in all.`)
  const lastFrame = (seconds * H3_FPS - 1) / H3_FPS
  return {
    first: parts.first || null,
    last: parts.last || null,
    guides: parts.guides.map((guide) => ({ key: guide.key, at: round2(Math.min(seconds, Math.max(0, finite(guide.at, 'A guide time')))) })).sort((a, b) => a.at - b.at),
    continueFrom: parts.continueFrom ? { key: parts.continueFrom.key, audio: Boolean(parts.continueFrom.audio) } : null,
    audioAt: parts.audioAt ? { key: parts.audioAt.key, at: round2(Math.min(lastFrame, Math.max(0, finite(parts.audioAt.at, 'The audio time')))) } : null,
    pictures: parts.pictures.map((picture) => ({ key: picture.key, name: picture.name ?? '', notes: picture.notes ?? '', retention: picture.retention ?? 'fully_preserved' })),
    videos: parts.videos.map((item) => ({ key: item.key, use: item.use ?? 'reference', audio: Boolean(item.audio), notes: item.notes ?? '', retention: item.retention ?? 'fully_preserved' })),
    audios: parts.audios.map((item) => ({ key: item.key, use: item.use ?? 'voice', speaker: item.speaker ?? null, notes: item.notes ?? '', retention: item.retention ?? 'reference' })),
    control: control(parts.control),
  }
}

function words(current: H3Words, patch: Partial<H3Words>): H3Words {
  const next: H3Words = { ...current, ...patch }
  const shots = (patch.shots ?? current.shots).map((shot, index) => ({ id: shot.id || crypto.randomUUID(), at: index === 0 ? 0 : Math.max(0, round2(finite(shot.at, 'A shot time'))), text: shot.text ?? '' }))
  next.shots = shots.length ? shots : [{ id: crypto.randomUUID(), at: 0, text: '' }]
  next.lines = (patch.lines ?? current.lines).map((line) => ({ ...line, id: line.id || crypto.randomUUID() }))
  next.embeddings = [...new Set((patch.embeddings ?? current.embeddings).map((name) => name.trim()).filter(Boolean))]
  next.raw = typeof next.raw === 'string' && next.raw.trim() === '' ? null : next.raw
  return next
}

function look(current: ScratchLook, patch: Partial<ScratchLook>): ScratchLook {
  const next = { ...current }
  if (patch.engine !== undefined) next.engine = patch.engine.trim() || fail('Name the engine.')
  if (patch.model !== undefined) next.model = patch.model?.trim() || null
  if (patch.loras !== undefined) next.loras = pageLoras(patch.loras, 'picture')
  if (patch.steps !== undefined) next.steps = patch.steps === null ? null : whole(finite(patch.steps, 'Steps'), 1, 150, 'Steps')
  if (patch.refine !== undefined) next.refine = patch.refine
  if (patch.face !== undefined) next.face = patch.face
  if (patch.sampler !== undefined) next.sampler = patch.sampler?.trim() || null
  if (patch.scheduler !== undefined) next.scheduler = patch.scheduler?.trim() || null
  if (patch.cfg !== undefined) next.cfg = patch.cfg === null ? null : Math.min(30, Math.max(0, finite(patch.cfg, 'CFG')))
  if (patch.negative !== undefined) next.negative = patch.negative?.trim() || null
  if (patch.scale !== undefined) next.scale = patch.scale === null ? null : patch.scale === 1 || patch.scale === 1.5 || patch.scale === 2 ? patch.scale : fail('The picture size is 1, 1.5 or 2 times H3\'s.')
  // another engine is another model and set of LoRAs: nothing of the old one carries over unless the change names it
  if (patch.engine !== undefined && patch.engine.trim() !== current.engine) {
    if (patch.model === undefined) next.model = null
    if (patch.loras === undefined) next.loras = []
    if (patch.steps === undefined) next.steps = null
    if (patch.refine === undefined) next.refine = null
    if (patch.face === undefined) next.face = null
    if (patch.sampler === undefined) next.sampler = null
    if (patch.scheduler === undefined) next.scheduler = null
    if (patch.cfg === undefined) next.cfg = null
    if (patch.negative === undefined) next.negative = null
  }
  return next
}

/** The most voices a string casts (the speakers H3 takes in one clip, contracts/validation.ts). */
const CAST_MAX = 8

/** The cast as the session keeps it: ids `S1`…, each once, a name and a voice trimmed. */
function cast(list: H3Speaker[]): H3Speaker[] {
  if (list.length > CAST_MAX) fail(`The string casts at most ${CAST_MAX} voices.`)
  const seen = new Set<string>()
  return list.map((speaker) => {
    const id = speaker.id.trim().toUpperCase()
    if (!/^S\d{1,2}$/.test(id)) fail(`"${speaker.id}" is not a voice: voices are S1, S2, S3…`)
    if (seen.has(id)) fail(`${id} is in the cast twice.`)
    seen.add(id)
    const age = typeof speaker.age === 'number' && Number.isFinite(speaker.age) ? Math.round(speaker.age) : null
    return { id, name: (speaker.name ?? '').trim(), voice: speaker.voice.trim(), ...age !== null ? { age } : {} }
  })
}

/** The string's rows after a change: only row 1 and a new-scene row open on a picture of their own, the others continue the row above. */
const onlyFirstOpens = (rows: ScratchRow[]): ScratchRow[] => rows.map((row, index) => index > 0 && row.first && row.fresh !== true ? { ...row, first: null } : row)
/** A string's later rows open on the row above; an H3Test's videos each keep their own start picture. */
const opens = (session: ScratchSession, rows: ScratchRow[]): ScratchRow[] => session.kind === 'test' ? rows : onlyFirstOpens(rows)

/** A row's cuts moved with its length: each keeps its place in proportion, to the hundredth of a second (shot 1 stays at 0). */
function rescaledCuts(words: ScratchRow['words'], from: number, to: number): ScratchRow['words'] {
  if (!(from > 0) || from === to) return words
  return { ...words, shots: words.shots.map((shot, index) => (index === 0 ? shot : { ...shot, at: round2((shot.at * to) / from) })) }
}

/**
 * The length new rows start with, changed from `from` to `seconds`: every row that still ran the old one moves with it (its inputs
 * stay inside it and its cuts move in proportion); a row with a length of its own keeps it; takes already made keep theirs.
 */
function withLength(session: ScratchSession, from: number, seconds: number): ScratchSession {
  return {
    ...session, video: { ...session.video, seconds },
    rows: session.rows.map((row) => row.seconds !== from || row.seconds === seconds ? row : { ...row, seconds, media: rowMedia(row.media, seconds), words: rescaledCuts(row.words, row.seconds, seconds) }),
  }
}

/** A row's inputs held to H3's counts and the clip's length, as the draft's are (`normalizeParts`). */
function rowMedia(media: ScratchRowMedia, seconds: number): ScratchRowMedia {
  const parts = normalizeParts({ ...emptyParts(), ...media }, seconds)
  return { last: parts.last, guides: parts.guides, audioAt: parts.audioAt, pictures: parts.pictures, videos: parts.videos, audios: parts.audios, control: parts.control }
}

/**
 * One row patched: words merged like the draft's, a picture only on row 1, its own length on the frame grid (within the card's
 * `maxFrames`; its inputs stay inside it, and its cuts move in proportion unless the patch writes its words too), a seed fixed or free.
 */
function row(current: ScratchRow, patch: Extract<ScratchChange, { kind: 'row' }>['row'], top: boolean, test = false, maxFrames?: number): ScratchRow {
  const next = { ...current }
  if (patch.fresh !== undefined) {
    if (patch.fresh && top && !test) fail('Row 1 always opens a scene: it needs no new-scene switch.')
    next.fresh = Boolean(patch.fresh)
    // a row that starts a scene, or stops starting one, is made from other inputs: its takes are old, the next finished one is the one it uses
    if (next.fresh !== (current.fresh === true) && patch.chosenTakeId === undefined && !test) next.chosenTakeId = null
  }
  // row 1, a new scene and an H3Test shot open on a picture of their own
  const first = top || test || next.fresh === true
  const seconds = patch.seconds !== undefined ? snapSeconds(patch.seconds, maxFrames) : current.seconds
  if (patch.media !== undefined || seconds !== current.seconds) next.media = rowMedia({ ...current.media, ...patch.media }, seconds)
  if (patch.words !== undefined) next.words = words(current.words, patch.words)
  else if (seconds !== current.seconds) next.words = rescaledCuts(current.words, current.seconds, seconds)
  next.seconds = seconds
  if (patch.first !== undefined) {
    if (patch.first && !first) fail('Only the first row and a new scene open on a picture: this row continues the row above. Make it a new scene first.')
    next.first = patch.first || null
    // a new opening picture makes the row's takes old: the next finished take is the one it uses (an H3Test video keeps the take the user made active)
    if (next.first !== current.first && patch.chosenTakeId === undefined && !test) next.chosenTakeId = null
  }
  if (patch.carryAudio !== undefined) next.carryAudio = Boolean(patch.carryAudio)
  if (patch.carryRefs !== undefined) next.carryRefs = Boolean(patch.carryRefs)
  if (patch.beat !== undefined) next.beat = String(patch.beat).trim().slice(0, 600)
  if (patch.ends !== undefined) next.ends = String(patch.ends).trim().slice(0, 600)
  if (patch.seed !== undefined) next.seed = patch.seed === null ? null : whole(finite(patch.seed, 'The seed'), 0, Number.MAX_SAFE_INTEGER, 'The seed')
  if (patch.chosenTakeId !== undefined) next.chosenTakeId = patch.chosenTakeId || null
  if (patch.linked !== undefined) {
    next.linked = Boolean(patch.linked)
    // following again takes the video above's references back (a follower's own pictures are otherwise kept)
    if (patch.linked && patch.ownPictures === undefined) next.ownPictures = false
  }
  if (patch.ownPictures !== undefined) next.ownPictures = Boolean(patch.ownPictures)
  return next
}

function rowIndex(session: ScratchSession, rowId: string): number {
  const index = session.rows.findIndex((item) => item.id === rowId)
  return index >= 0 ? index : fail('There is no such row.')
}

export function applyChange(session: ScratchSession, change: ScratchChange, context: ChangeContext = {}): ScratchSession {
  switch (change.kind) {
    case 'name': {
      const name = change.name.trim()
      if (!name) fail('A session needs a name.')
      return { ...session, name }
    }
    case 'select':
      return { ...session, selectedTakeId: change.takeId }
    case 'active':
      rowIndex(session, change.rowId)
      return { ...session, activeRowId: change.rowId }
    case 'overrides':
      return { ...session, overrides: change.overrides }
    case 'rules': {
      const rules = change.rules.map((rule) => ({ id: rule.id || crypto.randomUUID(), text: rule.text.trim() })).filter((rule) => rule.text)
      return { ...session, rules }
    }
    case 'pictures':
      return { ...session, pictures: look(session.pictures, change.look) }
    case 'opening':
      return { ...session, opening: change.opening === 'words' ? 'words' : change.opening === 'picture' ? 'picture' : fail('A scene opens on a picture or on words.') }
    case 'edits':
      return { ...session, edits: look(session.edits, change.look) }
    case 'music':
      return { ...session, music: music(session.music, change.music) }
    case 'video': {
      const next = video(session.video, change.video, context)
      // a shorter clip pulls the guides and the audio clip back inside it, and every row that ran the old length takes the new one
      if (next.seconds === session.video.seconds) return { ...session, video: next }
      return withLength({ ...session, video: next, draft: { ...session.draft, parts: normalizeParts(session.draft.parts, next.seconds) } }, session.video.seconds, next.seconds)
    }
    case 'parts':
      return { ...session, draft: { ...session.draft, parts: normalizeParts({ ...session.draft.parts, ...change.parts }, session.video.seconds) } }
    case 'words':
      return { ...session, draft: { ...session.draft, words: words(session.draft.words, change.words) } }
    case 'cast':
      return { ...session, cast: cast(change.cast) }
    case 'script':
      return { ...session, script: change.script }
    case 'length': {
      const seconds = snapSeconds(Math.min(H3_SECONDS.max, Math.max(H3_SECONDS.min, finite(change.seconds, 'The length'))), context.maxFrames)
      return withLength(session, session.video.seconds, seconds)
    }
    case 'addRow': {
      const at = change.after ? rowIndex(session, change.after) + 1 : session.rows.length
      const added = newRow(crypto.randomUUID(), session.video.seconds)
      added.words = words(added.words, change.words ?? {})
      return { ...session, rows: opens(session, [...session.rows.slice(0, at), added, ...session.rows.slice(at)]) }
    }
    case 'row': {
      const index = rowIndex(session, change.rowId)
      // every row runs its own length, as long as what happens in it
      // an H3Test shot opens on a picture of its own; a Scratch string's later rows continue the row above unless they open a new scene
      // a row that stops being a new scene gives up its start picture
      return { ...session, rows: opens(session, session.rows.map((item, at) => at === index ? row(item, change.row, index === 0, session.kind === 'test', context.maxFrames) : item)) }
    }
    case 'autoAsked':
      return { ...session, autoAskedAt: finite(change.at, 'The time') }
    case 'redo': {
      // null clears the ask (the page took it); a video names where the rerender starts, and it runs from there to the end
      if (change.rowId === null) return { ...session, redo: null }
      if (!session.rows.some((row) => row.id === change.rowId)) fail('There is no such video.')
      return { ...session, redo: { from: change.rowId, feedback: (change.feedback ?? '').trim(), at: finite(change.at, 'The time') } }
    }
    case 'recipe': {
      const recipes = { ...session.recipes }
      if (change.choice === null) delete recipes[change.recipe]
      else recipes[change.recipe] = { ...change.choice.checkpoints ? { checkpoints: { frames: change.choice.checkpoints.frames, references: change.choice.checkpoints.references } } : {}, ...change.choice.loras ? { loras: pageLoras(change.choice.loras, 'video') } : {} }
      return { ...session, recipes }
    }
    case 'removeRow': {
      const index = rowIndex(session, change.rowId)
      // the string keeps at least one row: deleting the only one leaves a new empty row in its place (its takes stay, as any deleted row's)
      if (session.rows.length === 1) return { ...session, rows: [newRow(crypto.randomUUID(), session.video.seconds)] }
      return { ...session, rows: opens(session, session.rows.filter((_item, at) => at !== index)) }
    }
    case 'moveRow': {
      const index = rowIndex(session, change.rowId)
      const rows = [...session.rows]
      const [moved] = rows.splice(index, 1)
      rows.splice(Math.min(rows.length, Math.max(0, Math.round(finite(change.to, 'The place')))), 0, moved!)
      return { ...session, rows: opens(session, rows) }
    }
  }
}
