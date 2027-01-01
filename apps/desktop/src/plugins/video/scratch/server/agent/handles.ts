import type { ImageJob } from '~/lib/image-runs/types'
import { H3_FPS, h3Frames, h3SpeechBudget, h3SpokenWords } from '~/lib/video/h3'
import type { H3Words } from '~/lib/video/types'
import type { JsonValue } from '~/server/agents/tools'
import type { AgentServices } from '~/server/agents/services'
import type { MediaItem, MediaKind, ScratchRow, ScratchSession, ScratchTake, ScratchView } from '../../contracts/types'
import { plannedClip } from '../../domain/clip'
import { rowMediaUses } from '../../domain/row-place'
import { estimateTake } from '../../domain/eta'
import { carriedRefs, chosenTake, continuedRow, openingOf, opensScene, rowDraft, rowParts, rowProblems, rowSpeakers, rowTask } from '../../domain/rows'
import { castNames, retold, sentencesOf, storySentences } from '../../domain/story'
import { continueCall, rowsWords, scriptProgress, wordsKey } from '../../domain/script'
import { fitSeconds, SLACK_SECONDS, wordsTime } from '../../domain/timing'
import { videoBackend } from '../context'
import type { ScratchService } from '../service-types'

/**
 * The short handles Bit names things by on Scratch (rows by number from 1, takes by number, bin pictures by number or label)
 * and how the string reads to it: numbers and words, never ids. Pure apart from `scratchService`: tools.ts and profile.ts share them.
 */

/** A mistake the model can fix: what was wrong and the exact corrected call. */
export class Teach extends Error {
  constructor(message: string, readonly fix: string) { super(message) }
}

/** Whether the workspace allows adult content (its NSFW setting): the adult rule reads it; unknown is no. */
export const adultAllowed = async (): Promise<boolean> => await (await import('~/server/models-policy/policy')).modelPolicy().then((policy) => policy.nsfwAllowed === true).catch(() => false)

/** The one server surface the tools use (the page's server functions call the same). */
export const scratchService = (services: AgentServices): ScratchService => videoBackend(services).service

export const clip = (text: string, length = 90) => {
  const flat = text.replace(/\s+/g, ' ').trim()
  return flat.length > length ? `${flat.slice(0, length - 1)}…` : flat
}

/** Case, spacing and punctuation do not matter in a name. */
export const norm = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '')

/** The item a name means: exact, else the unique prefix, else the unique "contains"; `many` lists an unclear match. */
export function matchName<T>(items: readonly T[], text: string, names: (item: T) => string[]): { item: T | null; many: T[] } {
  const wanted = norm(text)
  if (!wanted) return { item: null, many: [] }
  const stages: ((name: string) => boolean)[] = [(name) => name === wanted, (name) => name.startsWith(wanted), (name) => name.includes(wanted)]
  for (const stage of stages) {
    const hits = items.filter((item) => names(item).some((name) => stage(norm(name))))
    if (hits.length === 1) return { item: hits[0]!, many: [] }
    if (hits.length > 1) return { item: null, many: hits }
  }
  return { item: null, many: [] }
}

/** A comma (or newline, semicolon) separated list. */
export const splitList = (text: string | undefined) => (text ?? '').split(/[,;\n]+/).map((part) => part.trim()).filter(Boolean)

/** Seconds as people say them: `5 s`, `2.5 s`. */
/**
 * Seconds as Bit reads them: to the hundredth, so a length on H3's frame grid reads as what it is (362 frames is 15.08 s, not
 * "15.1 s", a number past H3's 15 s that a tool would refuse) and the number read back lands on the same frames.
 */
export const secondsText = (seconds: number) => `${Math.round(seconds * 100) / 100} s`
export const lengthWords = (seconds: number) => `${secondsText(seconds)} (${h3Frames(seconds)} frames)`

// ---- the bin (pictures for the first frame), by number ------------------------------------------

/** A bin item with the number Bit and the State call it by (oldest first: numbers never shift when something is added). */
export type Binned = { number: number; item: MediaItem }

export const binOf = (media: readonly MediaItem[]): Binned[] => [...media].sort((a, b) => a.createdAt - b.createdAt).map((item, index) => ({ number: index + 1, item }))

const stateNote = (item: MediaItem) => item.state === 'ready' ? '' : item.state === 'running' ? ', being made' : ', failed'
/** `#3 June walking (picture)`, with its state while it is not ready. */
export const mediaWord = (entry: Binned) => `#${entry.number} ${entry.item.label} (${entry.item.kind}${stateNote(entry.item)})`

/** A picture with what it shows, as far as the session knows it: the words it was drawn from, or the edit that made it. */
export function pictureWord(entry: Binned): string {
  const { origin } = entry.item
  const shows = origin.by === 'generate' ? `drawn from "${clip(origin.prompt, 220)}"` : origin.by === 'edit' ? `an edit: "${clip(origin.instruction, 160)}"` : ''
  return shows ? `${mediaWord(entry)}: ${shows}` : mediaWord(entry)
}

/** `#3` (or `3`, `#3 June`) to the number it names; null for a label. */
function binNumber(text: string): number | null {
  const match = text.trim().match(/^(?:#|no\.?\s*|item\s*|media\s*)?(\d+)\b/i)
  return match ? Number(match[1]) : null
}

const KIND_WORDS: Record<MediaKind, string> = { picture: 'pictures', video: 'videos', audio: 'audio clips' }
const listBin = (bin: readonly Binned[], kinds?: readonly MediaKind[]) => {
  const shown = kinds ? bin.filter((entry) => kinds.includes(entry.item.kind)) : bin
  return shown.length ? shown.slice(0, 12).map(mediaWord).join('; ') : 'nothing yet'
}

/**
 * The bin item a call names: "#3", "3", or its label (forgiving). `kinds` narrows what may be named (a number pointing at the
 * wrong kind is refused with the reason); `ready` refuses an item still being made or failed.
 */
export function mediaNamed(media: readonly MediaItem[], ref: string | number, options: { kinds?: readonly MediaKind[]; ready?: boolean; example: string }): Binned {
  const bin = binOf(media)
  const text = String(ref).trim()
  const kinds = options.kinds
  const wording = kinds ? kinds.map((kind) => KIND_WORDS[kind]).join(' or ') : 'items'
  const number = binNumber(text)
  let found: Binned | null = null
  if (number !== null && (/^(?:#|no\.?\s*|item\s*|media\s*)?\d+$/i.test(text) || !bin.some((entry) => norm(entry.item.label) === norm(text)))) {
    found = bin[number - 1] ?? null
    if (!found) throw new Teach(`The bin has no item #${number}. ${bin.length ? `It holds #1 to #${bin.length}.` : 'The bin is empty.'}`, bin.length ? options.example : 'make_picture(row=1, prompt="...") or ask the user to drop a picture in')
  } else {
    const pool = kinds ? bin.filter((entry) => kinds.includes(entry.item.kind)) : bin
    const { item, many } = matchName(pool, text, (entry) => [entry.item.label])
    if (!item) {
      throw new Teach(
        many.length ? `"${text}" matches several ${wording}: ${many.slice(0, 6).map(mediaWord).join('; ')}.` : `No ${wording} in the bin match "${text}". The bin has: ${listBin(bin, kinds)}.`,
        many.length ? options.example : 'read_scratch()',
      )
    }
    found = item
  }
  if (kinds && !kinds.includes(found.item.kind)) throw new Teach(`${mediaWord(found)} is a ${found.item.kind}; this takes ${wording}. The bin has: ${listBin(bin, kinds)}.`, options.example)
  if (options.ready && found.item.state !== 'ready') {
    throw new Teach(found.item.state === 'running' ? `${mediaWord(found)} is still being made.` : `${mediaWord(found)} failed${found.item.error ? `: ${clip(found.item.error, 120)}` : ''}.`, found.item.state === 'running' ? 'wait()' : 'make_picture(row=1, prompt="...") to make it again')
  }
  return found
}

// ---- rows and takes, by number --------------------------------------------------------------------

/** A row by its number (1 is the top of the string), or why not. */
export function rowNumbered(rows: readonly ScratchRow[], ref: string | number, example = 'read_scratch()'): { row: ScratchRow; number: number } {
  const number = typeof ref === 'number' ? ref : Number(String(ref).replace(/^\s*(row\s*)?#?/i, ''))
  const row = Number.isInteger(number) ? rows[number - 1] : undefined
  if (row) return { row, number }
  throw new Teach(
    `There is no row ${String(ref)}. ${rows.length ? `The string has rows 1 to ${rows.length}.` : 'The string has no rows yet.'}`,
    rows.length ? example : 'add_row(shot="...")',
  )
}

/** The takes made for a row, oldest first. */
export const rowTakes = (takes: readonly ScratchTake[], row: ScratchRow) => takes.filter((item) => item.rowId === row.id).sort((a, b) => a.number - b.number)

/** A take of this row by its number (the number the page shows: `Take 3`), or why not. */
export function takeOfRow(takes: readonly ScratchTake[], row: ScratchRow, rowNumber: number, ref: string | number): ScratchTake {
  const number = typeof ref === 'number' ? ref : Number(String(ref).replace(/^\s*(take\s*)?#?/i, ''))
  const mine = rowTakes(takes, row)
  const found = Number.isInteger(number) ? mine.find((item) => item.number === number) : undefined
  if (found) return found
  const numbers = mine.map((item) => item.number)
  throw new Teach(
    `Row ${rowNumber} has no take ${String(ref)}. ${numbers.length ? `Its takes are ${numbers.join(', ')}.` : 'It has no takes yet.'}`,
    numbers.length ? `choose_take(row=${rowNumber}, take=${numbers.at(-1)})` : `render_row(row=${rowNumber})`,
  )
}

const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? '' : 's'}`

/** The latest stitched video in the bin, or null. */
export const stitchedOf = (media: readonly MediaItem[]): Binned | null => binOf(media).filter((entry) => entry.item.origin.by === 'stitch').at(-1) ?? null

// ---- how a row reads ------------------------------------------------------------------------------

/** What keeps a row from rendering: the string's rule (a later row needs the row above's chosen take) and the words' own problems. */
export function problemsOfRow(session: ScratchSession, row: ScratchRow, takes: readonly ScratchTake[]): string[] {
  const own = rowProblems(session, row, [...takes])
  let planned: string[] = []
  try { planned = plannedClip({ video: { ...session.video, seconds: row.seconds }, draft: rowDraft(session, row, [...takes]) }).problems } catch { planned = [] }
  return [...own, ...planned]
}

/** What may make a row come out worse though it renders (`h3Warnings` on the row as it would render), what it tells again, and a length its words do not fit. */
export function warningsOfRow(session: ScratchSession, row: ScratchRow, takes: readonly ScratchTake[], maxFrames?: number): string[] {
  let planned: string[] = []
  try { planned = plannedClip({ video: { ...session.video, seconds: row.seconds }, draft: rowDraft(session, row, [...takes]) }).warnings } catch { planned = [] }
  const repeats = repeatsOf(session, row, takes).map((item) => `Tells row ${item.row} again: "${clip(item.sentence, 140)}" A later row shows only what happens next: one short sentence of where everyone is, then its new beat.`)
  return [...planned, ...repeats, ...lengthWarnings(session, row, maxFrames)]
}

/**
 * A row's length against what its words take at natural speed (domain/timing.ts `wordsTime`): more than it runs, with the exact
 * call that gives it the seconds (or a split past the longest row), or so much less that H3 would play it in slow motion.
 */
export function lengthWarnings(session: ScratchSession, row: ScratchRow, maxFrames?: number): string[] {
  const index = session.rows.findIndex((item) => item.id === row.id)
  if (index < 0 || session.kind === 'test') return []
  const time = wordsTime(row.words, index > 0 && row.fresh !== true)
  if (!time || !(time.actions + time.lines > 0)) return []
  const number = index + 1
  const fit = fitSeconds(time.total, maxFrames)
  if (fit.over) return [`Its words take about ${secondsText(time.total)} at natural speed: more than the longest row runs. Split it: give the later part of its beat to a new row (add_row(after=${number}, beat="..."), then move those actions and lines there).`]
  if (time.total > row.seconds + 0.5) return [`Its words take about ${secondsText(time.total)} at natural speed and it runs ${secondsText(row.seconds)}: it would come out rushed. Give it the seconds: set_row(row=${number}, seconds=${fit.seconds}).`]
  if (row.seconds > fit.seconds + SLACK_SECONDS) return [`Its words take only about ${secondsText(time.total)} and it runs ${secondsText(row.seconds)}: H3 stretches them into slow motion. Shorten it: set_row(row=${number}, seconds=${fit.seconds}).`]
  return []
}

// ---- the story's spine ---------------------------------------------------------------------------------------------------

/**
 * The sentences of a later row's shots that tell again what a row above already showed (domain/story.ts `retold`: a sentence, or
 * a clause of it, sharing most of its content words with one sentence above). Where the row above ends (its take's described
 * last frame, or its planned ends) is not a repeat: a later row opens on those frames, says where everyone is, then shows what
 * happens next.
 */
export function repeatsOf(session: ScratchSession, row: ScratchRow, takes: readonly ScratchTake[] = []): { row: number; sentence: string }[] {
  const index = session.rows.findIndex((item) => item.id === row.id)
  if (index <= 0 || row.words.raw !== null) return []
  const names = castNames(session.cast)
  const earlier = storySentences(session.rows.slice(0, index).map((item, at) => ({ row: at + 1, texts: item.words.shots.map((shot) => shot.text) })), names)
  const above = session.rows[index - 1]!
  // a new scene is a new start: its opening describes the place and everyone in full, and only what happens after it is held to the story
  if (row.fresh === true) return retold(row.words.shots.flatMap((shot, at) => at === 0 ? sentencesOf(shot.text).slice(1) : [shot.text]), earlier, [], names)
  return retold(row.words.shots.map((shot) => shot.text), earlier, [takeEnding(above, takes) ?? '', above.ends], names)
}

/** Where a row's chosen take really ends, in words (its last frame, described), or null when not known. */
export function takeEnding(row: ScratchRow, takes: readonly ScratchTake[]): string | null {
  const chosen = chosenTake(row, [...takes])
  return chosen?.ending?.state === 'ready' && chosen.ending.caption.trim() ? chosen.ending.caption.trim() : null
}

/** The row above's ending as the next row starts from it: its take's real last frame when known, else the ending planned for it; null for a row that opens a scene. */
export function startsFrom(session: ScratchSession, row: ScratchRow, takes: readonly ScratchTake[]): string | null {
  const above = continuedRow(session, row)
  if (!above) return null
  return takeEnding(above, takes) ?? (above.ends.trim() || null)
}

/** A row's spoken words against what it holds: "18 of about 32 words" (a row that continues starts on a replayed second, so it holds fewer). */
export function speechOf(session: ScratchSession, row: ScratchRow): string {
  const later = !opensScene(session, row)
  return `${h3SpokenWords(row.words)} of about ${h3SpeechBudget(row.seconds, later)} words`
}

/** A voice of the cast in one line: `S1 June: a woman in her thirties, low warm voice`. */
export const voiceWord = (speaker: { id: string; name?: string; voice: string }, length = 90) => `${speaker.id}${speaker.name?.trim() ? ` ${speaker.name.trim()}` : ''}: ${speaker.voice.trim() ? clip(speaker.voice, length) : 'no voice yet'}`

/** The words in short, one per line. */
export function wordsLines(words: H3Words, speech?: string): string[] {
  const lines: string[] = []
  if (words.raw !== null) lines.push(`The prompt is a raw override (${clip(words.raw, 80)}): the fields below are not sent.`)
  lines.push(`Style: ${words.style.trim() ? clip(words.style, 100) : 'empty'}`)
  for (const [index, shot] of words.shots.entries()) lines.push(`Shot ${index + 1}${index ? ` (cuts in at ${secondsText(shot.at)})` : ''}: ${shot.text.trim() ? clip(shot.text, 100) : 'empty'}`)
  if (words.lines.length) {
    const speakers = [...new Set(words.lines.map((line) => line.speaker))]
    lines.push(`Dialogue: ${count(words.lines.length, 'line')} by ${speakers.join(', ')}${speech ? ` (${speech})` : ''}`)
  }
  lines.push(`Soundscape: ${words.soundscape.trim() ? 'written' : 'empty'} · Music: ${words.music.trim() ? 'written' : 'empty'}${words.summary.trim() ? ' · Summary written' : ''}`)
  if (words.embeddings.length) lines.push(`Style embeddings: ${words.embeddings.join(', ')}`)
  return lines
}

/** A row's words in one phrase for the State: how much is written, not the text. */
export function wordsGist(words: H3Words, speech?: string): string {
  if (words.raw !== null) return `raw prompt "${clip(words.raw, 60)}"`
  const shots = words.shots.filter((shot) => shot.text.trim()).length
  const parts = [
    words.style.trim() ? `style "${clip(words.style, 40)}"` : 'no style', shots ? count(shots, 'shot') : 'no shot written',
    words.lines.length ? `${count(words.lines.length, 'spoken line')}${speech ? ` (${speech})` : ''}` : '', words.soundscape.trim() ? 'soundscape' : 'no soundscape', words.music.trim() ? 'music' : '',
    words.embeddings.length ? `embeddings ${words.embeddings.join(', ')}` : '',
  ]
  return parts.filter(Boolean).join(', ')
}

// ---- takes and running work -----------------------------------------------------------------------

export const isBusy = (item: { state: string }) => item.state === 'queued' || item.state === 'running'

/** A run's stage with its step: `Sampling · step 12/20`; bytes while it fetches a model. */
export function jobWord(job: ImageJob | undefined): string {
  if (!job) return 'waiting its turn'
  if (job.progress && job.progress.unit === 'bytes') return `${job.stage} ${Math.round(job.progress.value / Math.max(1, job.progress.max) * 100)}%`
  return job.progress ? `${job.stage} · step ${job.progress.value}/${job.progress.max}` : job.stage
}

/** Seconds a take still needs, from this session's finished takes of the same mode, size and frames (`estimateTake`); null without any to go by. */
export function etaSeconds(take: ScratchTake, takes: readonly ScratchTake[], now = Date.now()): number | null {
  const total = estimateTake(takes, { mode: take.tuning.mode, task: take.clip.task, width: take.clip.width, height: take.clip.height, frames: take.frames, steps: take.recipe?.steps ?? take.tuning.steps })
  if (total === null) return null
  return Math.max(0, Math.round(total - (take.timings.startedAt === null ? 0 : (now - take.timings.startedAt) / 1000)))
}

const etaText = (seconds: number | null) => seconds === null ? '' : seconds < 5 ? ', nearly done' : `, about ${seconds < 90 ? `${seconds} s` : `${Math.round(seconds / 60)} min`} left`

/** A take on one line: `Take 3 · ready · 5.2 s · seed 123 · chosen`. */
export function takeLine(take: ScratchTake, takes: readonly ScratchTake[], job: ImageJob | undefined, chosen: boolean, older = false, frames: number | null = null): string {
  const state = take.state === 'running' ? `running (${jobWord(job)}${etaText(etaSeconds(take, takes))})` : take.state === 'failed' ? `FAILED: ${take.error ? clip(take.error, 300) : 'the engine gave no reason'}` : take.state
  const otherLength = frames !== null && take.frames !== frames ? `made at ${secondsText(take.frames / H3_FPS)}, not the row's length (delete_takes(other_length=true), then render_row)` : ''
  return [`Take ${take.number}`, state, take.seconds !== null ? secondsText(take.seconds) : '', `seed ${take.tuning.seed}`, chosen ? 'chosen' : '', older ? 'made from older words than the row has now' : '', otherLength].filter(Boolean).join(' · ')
}

/** The takes of the string's rows made (or being made) at another length than their row runs now, by number. */
export function takesAtAnotherLength(view: Pick<ScratchView, 'session' | 'takes'>): ScratchTake[] {
  const frames = new Map(view.session.rows.map((row) => [row.id, h3Frames(row.seconds)]))
  return view.takes.filter((take) => take.rowId !== null && frames.has(take.rowId) && take.frames !== frames.get(take.rowId)).sort((a, b) => a.number - b.number)
}

/** Running work: the takes and the pictures being made, with their row and stage. */
export function workLines(view: Pick<ScratchView, 'session' | 'media' | 'takes'>, jobs: readonly ImageJob[]): string[] {
  const jobOf = (id: string) => jobs.find((job) => job.ownerId === id && job.running)
  const rowOf = (take: ScratchTake) => { const at = view.session.rows.findIndex((row) => row.id === take.rowId); return at >= 0 ? `row ${at + 1} ` : '' }
  return [
    ...view.takes.filter(isBusy).sort((a, b) => a.number - b.number).map((take) => `${rowOf(take)}take ${take.number}: ${take.state === 'queued' ? 'waiting its turn' : `${jobWord(jobOf(take.id))}${etaText(etaSeconds(take, view.takes))}`}`),
    ...binOf(view.media).filter((entry) => entry.item.state === 'running').map((entry) => `#${entry.number} ${entry.item.label}: ${jobWord(jobOf(entry.item.id))}`),
  ].slice(0, 12)
}

/** One row on a line: its number, length, opening, sound, words, takes. */
/**
 * What a row is made from, in words: row 1's start picture, the end picture, the guides at their times, each reference picture
 * with its `{{name}}`, the videos and audio clips with their use, the audio cue and the control video (its own inputs: what it
 * carries from the rows above is `carriedWords`). Bin items by number (`#3`). Empty when the row has nothing placed.
 */
export function rowInputs(view: ScratchView, row: ScratchRow, number: number): string[] {
  const bin = binOf(view.media)
  const word = (key: string) => { const entry = bin.find((item) => item.item.id === key); return entry ? `#${entry.number} ${entry.item.label}` : 'an item that is gone' }
  const parts = rowParts(row, opensScene(view.session, row))
  const lines: string[] = []
  if (parts.first) lines.push(`first frame ${word(parts.first)}`)
  if (parts.last) lines.push(`last frame ${word(parts.last)}`)
  parts.guides.forEach((guide, at) => lines.push(`guide ${at + 1} ${word(guide.key)} at ${secondsText(guide.at)}`))
  parts.pictures.forEach((item, at) => lines.push(`picture ${at + 1} {{${item.name}}} ${word(item.key)}${item.retention === 'fully_preserved' ? '' : ` (${item.retention})`}${item.notes.trim() ? `: ${clip(item.notes, 80)}` : ''}`))
  parts.videos.forEach((item, at) => lines.push(`video ${at + 1} ${word(item.key)} (${item.use}${item.audio ? ', with its sound' : ''})`))
  parts.audios.forEach((item, at) => lines.push(`audio ${at + 1} ${word(item.key)} (${item.use}${item.speaker ? ` for ${item.speaker}` : ''})`))
  if (parts.audioAt) lines.push(`audio cue ${word(parts.audioAt.key)} from ${secondsText(parts.audioAt.at)}`)
  if (parts.control) lines.push(`control ${parts.control.type}${parts.control.source.kind === 'video' ? ` from ${word(parts.control.source.key)}` : ''}${parts.control.type === 'inpaint' && parts.control.mask ? ` masked by ${word(parts.control.mask)}` : ''}`)
  return lines
}

/** The references a row carries from the rows above, apart from its own: `{{Anna}} from row 1`. */
export function carriedWords(session: ScratchSession, row: ScratchRow): string[] {
  const carried = carriedRefs(session, row.id)
  return [
    ...carried.pictures.map((item) => `{{${item.name}}} from row ${item.from}`),
    ...carried.audios.map((item) => `audio (${item.use}${item.speaker ? ` for ${item.speaker}` : ''}) from row ${item.from}`),
  ]
}

export function rowLine(view: ScratchView, row: ScratchRow, number: number, jobs: readonly ImageJob[]): string {
  const { session, takes } = view
  const jobOf = (id: string) => jobs.find((job) => job.ownerId === id && job.running)
  const above = continuedRow(session, row)
  const inputs = rowInputs(view, row, number)
  const own = rowParts(row, !above)
  const withRefs = own.pictures.length + own.videos.length + own.audios.length > 0
  const opening = above ? `continues row ${number - 1}${row.carryAudio ? ' with its sound' : ', new sound'}` : `${number > 1 ? 'NEW SCENE (cut from row ' + (number - 1) + '), ' : 'opens the string, '}${openingWords(view, row, withRefs)}`
  const carried = carriedWords(session, row)
  const mine = rowTakes(takes, row)
  const chosen = chosenTake(row, [...takes])
  const older = olderWords(session, row, takes)
  const shown = mine.length ? mine.map((item) => takeLine(item, takes, jobOf(item.id), chosen?.id === item.id, older(item), h3Frames(row.seconds))).join(' | ') : 'no takes'
  const real = takeEnding(row, takes)
  const spine = `beat: ${row.beat.trim() ? `"${clip(row.beat, 160)}"` : 'not written'} · ends: ${row.ends.trim() ? `"${clip(row.ends, 140)}"` : 'not written'}${real ? ` · its take really ends on: "${clip(real, 160)}"` : ''}`
  return `Row ${number} · ${spine} · ${lengthWords(row.seconds)} · ${opening} · model: ${rowTask(session, row)}${number > 1 ? ` · carry references: ${row.carryRefs ? 'yes' : 'no'}` : ''}${carried.length ? ` · carried references: ${carried.join(', ')}` : ''}${inputs.length ? ` · ${inputs.filter((line) => !line.startsWith('first frame')).join(', ') || 'no other inputs'}` : ''} · ${row.seed === null ? 'new seed each take' : `seed ${row.seed}`} · ${wordsGist(row.words, speechOf(session, row))} · ${shown}`
}

/**
 * What a row that opens a scene opens on, in words: its start picture with what it was drawn from, else words alone, with what
 * Bit does about it (the session's `opening`: a picture is drawn before the first render).
 */
export function openingWords(view: Pick<ScratchView, 'session' | 'media'>, row: ScratchRow, withRefs = false): string {
  const entry = row.first ? binOf(view.media).find((item) => item.item.id === row.first) : undefined
  if (row.first && !entry) return 'opens on a picture that is gone (make_picture draws a new one)'
  if (entry) return `opens on ${entry.item.kind === 'picture' ? pictureWord(entry) : mediaWord(entry)}${withRefs ? ' (pinned at 0 s, with its references)' : ''}`
  const base = withRefs ? 'no start picture yet (its references and words only)' : 'no start picture yet (words alone)'
  return openingOf(view.session) === 'picture' ? `${base}: draw it with make_picture before its first render` : `${base}: the session opens scenes on words`
}

/** Whether a finished take of a row was made from other words than the row would send now (an edit, or a script laid out since). */
export function olderWords(session: ScratchSession, row: ScratchRow, takes: readonly ScratchTake[]): (take: ScratchTake) => boolean {
  const now = wordsKey(rowDraft(session, row, [...takes]).words)
  return (take) => take.state === 'ready' && wordsKey(take.words) !== now
}

/** The Writer's script in one line for the State: its version, what it answers, its logline, its rows and whether they are laid out. */
export function scriptLine(session: ScratchSession): string | null {
  const script = session.script
  if (!script) return null
  const laid = script.appliedAt === null ? 'not laid out on the rows yet (apply_script lays it out)' : 'laid out on the rows'
  const kept = script.problems.length ? ` · ${script.problems.length} problem${script.problems.length === 1 ? '' : 's'} kept with it (read_scratch shows them)` : ''
  const { planned, written, left } = scriptProgress(script)
  const rows = left.length
    ? `${planned} rows planned · ${written} written: rows ${rowsWords(left)} are not written yet, so the script is not whole (${continueCall(script)}, then apply_script())`
    : `${planned} row${planned === 1 ? '' : 's'}, every one written`
  return `Script v${script.version}${script.request.trim() ? ` for "${clip(script.request, 120)}"` : ''}: ${clip(script.logline, 200)} · ${rows} · ${laid}${kept}`
}

/** The script as read_scratch shows it: each row's beat, cause and ends, and what its checks still found. */
function scriptOut(session: ScratchSession): Record<string, JsonValue> {
  const script = session.script!
  return {
    version: script.version, logline: script.logline, laid_out: script.appliedAt !== null,
    rows: script.rows.map((row, index) => row.keep ? `row ${index + 1}: kept as it is` : !row.written ? `row ${index + 1}: ${clip(row.beat, 160)} (planned, not written yet)` : `row ${index + 1}: ${clip(row.beat, 160)}${row.cause.trim() ? ` (because ${clip(row.cause, 120)})` : ''} · ends: ${clip(row.ends, 120)}`),
    ...script.problems.length ? { problems: script.problems.slice(0, 12) } : {},
  }
}

// ---- read_scratch --------------------------------------------------------------------------------

/** The string as numbers and names, for `read_scratch`; `only` (a row number) adds that row's words in full and the prompt it would send. */
export function scratchSummary(view: ScratchView, jobs: readonly ImageJob[], only?: number, maxFrames?: number): Record<string, JsonValue> {
  const { session, media, takes } = view
  const jobOf = (id: string) => jobs.find((job) => job.ownerId === id && job.running)
  const stitched = stitchedOf(media)
  const rowOut = (row: ScratchRow, index: number): Record<string, JsonValue> => {
    const number = index + 1
    const above = continuedRow(session, row)
    const chosen = chosenTake(row, [...takes])
    const problems = problemsOfRow(session, row, takes)
    const warnings = warningsOfRow(session, row, takes, maxFrames)
    const { words } = row
    const speech = speechOf(session, row)
    const real = takeEnding(row, takes)
    const from = startsFrom(session, row, takes)
    const older = olderWords(session, row, takes)
    return {
      row: number, beat: row.beat, ends: row.ends, ...real ? { take_really_ends_on: real } : {}, ...from ? { starts_from: from } : {},
      seconds: row.seconds, frames: h3Frames(row.seconds), seed: row.seed,
      ...above ? { continues: `row ${number - 1}`, carry_sound: row.carryAudio } : { opens_scene: number > 1 ? `a new scene (a cut from row ${number - 1})` : 'the string\'s first scene', opens_on: openingWords(view, row) },
      ...number > 1 ? { carry_references: row.carryRefs } : {},
      model: rowTask(session, row),
      ...carriedWords(session, row).length ? { carried_references: carriedWords(session, row) } : {},
      inputs: rowInputs(view, row, number),
      words: only === number
        ? {
          ...words.raw !== null ? { raw_prompt: words.raw } : {},
          style: words.style, shots: words.shots.map((shot, at) => ({ shot: at + 1, at: shot.at, text: shot.text })),
          voices: rowSpeakers(session, row).map((speaker) => voiceWord(speaker, 200)),
          lines: words.lines.map((line, at) => ({ line: at + 1, speaker: line.speaker, shot: line.shot, ...line.action?.trim() ? { action: line.action } : {}, language: line.language, words: line.words, ...line.voiceover ? { voiceover: true } : {} })),
          speech,
          soundscape: words.soundscape, music: words.music, ...words.summary ? { summary: words.summary } : {}, embeddings: words.embeddings,
        }
        : wordsLines(words, speech),
      takes: rowTakes(takes, row).map((item) => takeLine(item, takes, jobOf(item.id), chosen?.id === item.id, older(item), h3Frames(row.seconds))),
      chosen_take: chosen ? chosen.number : null,
      problems, ...problems.length ? {} : { ready_to_render: true }, ...warnings.length ? { warnings } : {},
    }
  }
  const rows = session.rows.map(rowOut)
  const prompt = (() => {
    if (only === undefined) return null
    const row = session.rows[only - 1]
    if (!row) return null
    try { return plannedClip({ video: { ...session.video, seconds: row.seconds }, draft: rowDraft(session, row, [...takes]) }).prompt } catch { return null }
  })()
  return {
    session: session.name, canvas: `${session.video.size.width}x${session.video.size.height}`,
    cast: session.cast.map((speaker) => voiceWord(speaker, 200)),
    ...session.script ? { script: scriptOut(session) } : {},
    rows, ...prompt ? { prompt_sent: prompt } : {},
    stitched: stitched ? mediaWord(stitched) : null,
    bin: binOf(media).filter((entry) => entry.item.origin.by !== 'stitch').map((entry) => ({
      item: `#${entry.number}`, kind: entry.item.kind, label: entry.item.label, state: entry.item.state,
      ...entry.item.file?.seconds ? { seconds: Math.round(entry.item.file.seconds * 10) / 10 } : {},
      used: rowMediaUses(session, entry.item.id).map((use) => `row ${use.row} ${use.role}${use.index === null ? '' : ` ${use.index + 1}`}`), ...entry.item.error ? { error: clip(entry.item.error, 100) } : {},
      ...entry.item.origin.by === 'generate' ? { drawn_from: entry.item.origin.prompt } : entry.item.origin.by === 'edit' ? { edit: entry.item.origin.instruction } : {},
    })),
  }
}
