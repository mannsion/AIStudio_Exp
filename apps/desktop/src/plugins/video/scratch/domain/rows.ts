import { H3_LIMITS, H3_REFERENCE_FRAMES, H3_SECONDS, h3TailFrames } from '~/lib/video/h3'
import type { H3ReferenceAudio, H3ReferencePicture, H3ReferenceVideo, H3Speaker, H3Task, H3Words } from '~/lib/video/types'
import type { MediaItem, ScratchDraft, ScratchParts, ScratchRow, ScratchSession, ScratchTake } from '../contracts/types'
import { takeKey } from './clip'
import { emptyParts, emptyRowMedia, emptyWords } from './defaults'

/**
 * The string (Video › Scratch): rows of MiniMax H3 clips, each continuing the one above unless it opens a new scene. Pure rules shared by the server (a
 * row's draft, what keeps it from rendering, the stitch) and the page (the same words, so the page says what the server will).
 */

/** H3's continuation: the row above's last 22 frames open the next clip (src/server/video/h3.ts `H3_CONTINUE_FRAMES`). */
export const CONTINUE_FRAMES = 22

/** A new row: empty words, the session's length, the row above's sound and references carried on. */
export function newRow(id: string, seconds: number = H3_SECONDS.default, words: Partial<H3Words> = {}): ScratchRow {
  return { id, words: { ...emptyWords(), ...words }, first: null, media: emptyRowMedia(), carryAudio: true, carryRefs: true, seconds, seed: null, chosenTakeId: null, beat: '', ends: '' }
}

/** The ready take a row uses: its chosen one when ready, else none. */
export function chosenTake(row: ScratchRow, takes: ScratchTake[]): ScratchTake | null {
  const take = row.chosenTakeId ? takes.find((item) => item.id === row.chosenTakeId) : null
  return take?.state === 'ready' ? take : null
}

/** H3Test: a video's active output: the one the user made active, else its newest finished one. */
export function activeOutput(row: ScratchRow, takes: readonly ScratchTake[]): ScratchTake | null {
  const chosen = chosenTake(row, [...takes])
  if (chosen) return chosen
  return takes.filter((take) => take.rowId === row.id && take.state === 'ready').reduce<ScratchTake | null>((newest, take) => !newest || take.createdAt > newest.createdAt ? take : newest, null)
}

/** The row above `rowId`, or null for the first row. */
export function rowAbove(session: Pick<ScratchSession, 'rows'>, rowId: string): ScratchRow | null {
  const index = session.rows.findIndex((row) => row.id === rowId)
  return index > 0 ? session.rows[index - 1]! : null
}

/**
 * Whether a row opens a scene of its own: row 1, a new-scene row (`fresh`) and every H3Test shot. It continues nothing: it opens
 * on its own start picture (or its words), needs no take from the row above, and its take joins the one before with a cut.
 */
export function opensScene(session: Pick<ScratchSession, 'rows' | 'kind'>, row: ScratchRow): boolean {
  return session.kind === 'test' || row.fresh === true || session.rows.findIndex((item) => item.id === row.id) <= 0
}

/** The row a row continues (the row above), or null when it opens a scene. */
export function continuedRow(session: Pick<ScratchSession, 'rows' | 'kind'>, row: ScratchRow): ScratchRow | null {
  return opensScene(session, row) ? null : rowAbove(session, row.id)
}

/** What a scene opens on when Bit renders it (`opening`): a picture drawn with the picture setup, unless the session says words. */
export const openingOf = (session: Pick<ScratchSession, 'opening'>): 'picture' | 'words' => session.opening === 'words' ? 'words' : 'picture'

/** A row's own inputs, all of them: its start picture (a row that opens a scene), end picture, guides, references, timed audio clip and control. */
export function rowParts(row: ScratchRow, first: boolean): ScratchParts {
  const { media } = row
  return { ...emptyParts(), first: first ? row.first : null, last: media.last, guides: media.guides, audioAt: media.audioAt, pictures: media.pictures, videos: media.videos, audios: media.audios, control: media.control }
}

/** References a row takes from the rows above, each with the row it was placed on (1-based). */
export type CarriedRefs = { pictures: (H3ReferencePicture & { from: number })[]; audios: (H3ReferenceAudio & { from: number })[] }

const NO_CARRIED: CarriedRefs = { pictures: [], audios: [] }

/**
 * The references a row takes from above (`carryRefs`): the row above's reference pictures and audio clips, its own and what it
 * carried; a row's own reference of the same name (a picture's) or file replaces a carried one, and a row that does not carry
 * takes none and passes on only its own. Reference videos stay with their row.
 */
export function carriedRefs(session: Pick<ScratchSession, 'rows' | 'kind'>, rowId: string): CarriedRefs {
  const index = session.rows.findIndex((row) => row.id === rowId)
  // an H3Test shot stands alone: nothing carries into it
  if (index <= 0 || session.kind === 'test') return NO_CARRIED
  const mine = (row: ScratchRow, carried: CarriedRefs): CarriedRefs => ({
    pictures: carried.pictures.filter((ref) => !row.media.pictures.some((own) => own.name === ref.name || own.key === ref.key)),
    audios: carried.audios.filter((ref) => !row.media.audios.some((own) => own.key === ref.key)),
  })
  let into = NO_CARRIED
  for (let at = 0; at < index; at++) {
    const row = session.rows[at]!
    const kept = mine(row, into)
    const down: CarriedRefs = {
      pictures: [...kept.pictures, ...row.media.pictures.map((ref) => ({ ...ref, from: at + 1 }))],
      audios: [...kept.audios, ...row.media.audios.map((ref) => ({ ...ref, from: at + 1 }))],
    }
    into = session.rows[at + 1]!.carryRefs === false ? NO_CARRIED : down
  }
  return mine(session.rows[index]!, into)
}

/** What a row sends as references: the carried ones, then its own (its own first when H3's 9 pictures or 3 audio clips must choose), and its own videos. */
export function rowRefs(session: Pick<ScratchSession, 'rows' | 'kind'>, rowId: string): { pictures: H3ReferencePicture[]; videos: H3ReferenceVideo[]; audios: H3ReferenceAudio[] } {
  const row = session.rows.find((item) => item.id === rowId)
  if (!row) return { pictures: [], videos: [], audios: [] }
  const carried = carriedRefs(session, rowId)
  const { pictures, videos, audios } = row.media
  return {
    pictures: [...carried.pictures.slice(0, Math.max(0, H3_LIMITS.pictures - pictures.length)).map(({ from: _from, ...ref }) => ref), ...pictures],
    videos,
    audios: [...carried.audios.slice(0, Math.max(0, H3_LIMITS.audios - audios.length)).map(({ from: _from, ...ref }) => ref), ...audios],
  }
}

/** The H3 model a row renders on: the reference model as soon as it sends a reference (its own or carried), else the first/last-frame model. */
export function rowTask(session: Pick<ScratchSession, 'rows' | 'kind'>, row: ScratchRow): H3Task {
  const refs = rowRefs(session, row.id)
  return refs.pictures.length || refs.videos.length || refs.audios.length ? 'references' : 'frames'
}

/**
 * What a row is made from, as a draft the session's planner renders (`plannedClip` on `{ ...session, draft, video.seconds }`):
 * all its inputs (`rowParts`) with the references it carries (`rowRefs`); a later row continues the chosen take of the row above
 * (its last 22 frames, with their sound when `carryAudio`). On the reference model the start and end pictures are pinned as guides
 * (at 0 s and at the row's end: it holds no exact frame), and a continued take also goes in as a reference video ("continue"),
 * which holds the motion across the join (measured 2026-10-14), when a video slot is free.
 */
export function rowDraft(session: ScratchSession, row: ScratchRow, takes: ScratchTake[]): ScratchDraft {
  // a row that opens a scene (row 1, a new scene, an H3Test shot) continues nothing: it opens on its own start picture, or on its words
  const opens = opensScene(session, row)
  const above = opens ? null : rowAbove(session, row.id)
  const source = above ? chosenTake(above, takes) : null
  const own = rowParts(row, opens)
  const refs = rowRefs(session, row.id)
  const references = refs.pictures.length > 0 || refs.videos.length > 0 || refs.audios.length > 0
  const continued = source ? { key: takeKey(source.id), audio: row.carryAudio } : null
  const videos = continued && references && refs.videos.length < H3_LIMITS.videos && !refs.videos.some((item) => item.key === continued.key)
    ? [{ key: continued.key, use: 'continue' as const, audio: row.carryAudio, notes: 'the clip before this one, which this clip continues', retention: 'fully_preserved' as const, last: h3TailFrames(Math.min(H3_REFERENCE_FRAMES, source!.frames)) }, ...refs.videos]
    : refs.videos
  const pinned = [...own.first ? [{ key: own.first, at: 0 }] : [], ...own.guides, ...own.last ? [{ key: own.last, at: row.seconds }] : []].sort((a, b) => a.at - b.at)
  const parts: ScratchParts = references
    ? { ...own, first: null, last: null, guides: pinned, pictures: refs.pictures, videos, audios: refs.audios, continueFrom: continued }
    : { ...own, continueFrom: continued }
  return { parts, words: { ...row.words, style: rowStyle(session, row), speakers: rowSpeakers(session, row) } }
}

/**
 * The voices a row's prompt says: the cast's for every speaker its lines name, else the row's own (a row written before the
 * cast); a speaker neither knows is spoken by its id alone.
 */
export function rowSpeakers(session: Pick<ScratchSession, 'cast'>, row: ScratchRow): H3Speaker[] {
  const ids = [...new Set(row.words.lines.map((line) => line.speaker))]
  return ids.flatMap((id) => {
    const voice = session.cast.find((speaker) => speaker.id === id) ?? row.words.speakers.find((speaker) => speaker.id === id)
    return voice ? [voice] : []
  })
}

/** A row's style: its own, else the nearest one above it, so a string whose later rows leave the style empty keeps one look. */
export function rowStyle(session: ScratchSession, row: ScratchRow): string {
  if (row.words.style.trim()) return row.words.style
  const index = session.rows.findIndex((item) => item.id === row.id)
  for (let at = index - 1; at >= 0; at--) {
    const style = session.rows[at]!.words.style
    if (style.trim()) return style
  }
  return ''
}

/** What keeps a row from rendering beyond its words (the planner adds those): a row that continues needs the row above's chosen take. */
export function rowProblems(session: ScratchSession, row: ScratchRow, takes: ScratchTake[]): string[] {
  const index = session.rows.findIndex((item) => item.id === row.id)
  if (index < 0) return ['There is no such row.']
  if (opensScene(session, row)) return []
  const above = session.rows[index - 1]!
  return chosenTake(above, takes) ? [] : [`Row ${index} has no finished take to continue yet: render it (or choose one of its takes) first.`]
}

/**
 * A take that continues another take is stale once the row above chose a different one; a take of a row that opens a scene now is
 * stale when it continued a take (made before the row was a new scene), and one of a row that continues now when it continued nothing.
 */
export function continuesStale(session: ScratchSession, row: ScratchRow, take: ScratchTake, takes: ScratchTake[]): boolean {
  const above = rowAbove(session, row.id)
  if (session.kind === 'test' || !above) return false
  if (row.fresh === true) return take.clip.continueFrom !== null
  if (!take.clip.continueFrom) return true
  const source = chosenTake(above, takes)
  return !source || take.clip.continueFrom.key !== takeKey(source.id)
}

/**
 * The stitch: every row's chosen take in order; a continuation overlaps the take before by the frames it repeats (H3 draws
 * the row above's tail again, never exactly: a cut there jumps, so the two dissolve over them), a new scene joins with a cut;
 * or what is missing. An H3Test
 * joins every video's active output (`activeOutput`) in the list's order and leaves out a video that has none yet.
 */
export function stitchPlan(session: ScratchSession, takes: ScratchTake[]): { clips: { takeId: string; overlapFrames: number }[]; problems: string[] } {
  const problems: string[] = []
  if (session.kind === 'test') {
    const clips: { takeId: string; overlapFrames: number }[] = []
    for (const row of session.rows) {
      const take = activeOutput(row, takes)
      if (take) clips.push({ takeId: take.id, overlapFrames: take.clip.continueFrom && clips.length ? CONTINUE_FRAMES : 0 })
    }
    if (!clips.length) problems.push('No video has a finished output yet.')
    return { clips, problems }
  }
  const clips = session.rows.flatMap((row, index) => {
    const take = chosenTake(row, takes)
    if (!take) { problems.push(`Row ${index + 1} has no chosen finished take.`); return [] }
    return [{ takeId: take.id, overlapFrames: take.clip.continueFrom && index > 0 ? CONTINUE_FRAMES : 0 }]
  })
  if (!session.rows.length) problems.push('There are no rows.')
  return { clips, problems }
}

/**
 * H3Test: the inputs a video's render sends, as its raw prompt decides them. A Look clip (cut from a take) goes in as a picture to
 * follow, never with its sound (that video's speech would be mixed into this one's); a prompt that names no <Audio N> gets no
 * audio at all (a sound H3 is given without words for it comes out as babble).
 */
export function testRenderParts(parts: ScratchParts, media: readonly MediaItem[], raw: string): ScratchParts {
  let next: ScratchParts = { ...parts, videos: parts.videos.map((one) => media.find((item) => item.id === one.key)?.origin.by === 'clip' ? { ...one, audio: false } : one) }
  if (raw.trim() && !/<Audio \d+>/.test(raw)) next = { ...next, audios: [], audioAt: null, videos: next.videos.map((one) => ({ ...one, audio: false })) }
  return next
}
