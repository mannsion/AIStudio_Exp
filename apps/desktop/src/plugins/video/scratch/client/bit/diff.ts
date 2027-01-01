import type { Beat } from '~/components/bit'
import type { H3Words } from '~/lib/video/types'
import { T } from '../../contracts/targets'
import type { MediaItem, ScratchRow, ScratchSession, ScratchTake, ScratchView, TakeState } from '../../contracts/types'
import { emptyWords } from '../../domain/defaults'
import { R } from '../rows/targets'

/** The part of a scratch session's view Bit acts on: the session (its rows, video settings), its media and its takes (the live
 * runs, `jobs`, pass by it). Every field keeps the identity the query gives it. */
export type ScratchStaged = Pick<ScratchView, 'session' | 'media' | 'takes'>

/** Where a beat acts, and where it acts when that is not on screen. */
type Where = { target: string; fallback: string }
type TakeRef = { take: string; number: number; row: string | null }

/** A part of a scratch change Bit performs (the shared module's `Beat`), one of the kinds below. */
export type ScratchBeat = Omit<Beat<ScratchStaged>, 'kind'> & (
  /** a row joins the string, leaves it, or moves along it */
  | { kind: 'row-added'; row: string; number: number }
  | { kind: 'row-removed'; row: string; number: number }
  /** a field, a shot's text or time, the speakers, the embeddings in a row's words; `sound`: soundscape, music, speakers (headphones) */
  | ({ kind: 'words'; row: string; part: string; sound: boolean } & Where)
  | { kind: 'lines'; row: string; line: string; index: number; added: boolean }
  | { kind: 'raw'; row: string; set: boolean }
  /** a row's length, seed or sound choice */
  | ({ kind: 'row-setup'; row: string; part: 'seconds' | 'seed' | 'audio' | 'refs' } & Where)
  /** a picture put on (or taken off) row 1's first frame */
  | { kind: 'first'; row: string; media: string | null; label: string }
  | ({ kind: 'take-queued' } & TakeRef)
  | ({ kind: 'take-ready' } & TakeRef)
  | ({ kind: 'take-failed' } & TakeRef)
  | ({ kind: 'take-deleted' } & TakeRef)
  /** a row settles on a take */
  | { kind: 'chosen'; row: string; take: string; number: number | null }
  /** the string's stitch starts, is made, or fails */
  | { kind: 'stitch-started'; media: string }
  | { kind: 'stitched'; media: string }
  | { kind: 'stitch-failed'; media: string }
  /** a change with nothing to act out (a deletion, a reorder, a label, a take starting to run): it lands as soon as the beats before it did */
  | { kind: 'sync' }
)

type Commit = ScratchBeat['commit']

const same = (a: unknown, b: unknown): boolean => a === b || JSON.stringify(a) === JSON.stringify(b)
const failed = (state: TakeState) => state === 'failed' || state === 'cancelled'
const sync = (id: string, commit: Commit): ScratchBeat => ({ id, kind: 'sync', budgetMs: 0, commit })

// ---- the session ------------------------------------------------------------------------------

const putSession = (shown: ScratchStaged, change: (session: ScratchSession) => ScratchSession): ScratchStaged => ({ ...shown, session: change(shown.session) })
const putRows = (shown: ScratchStaged, change: (rows: ScratchRow[]) => ScratchRow[]): ScratchStaged => putSession(shown, (session) => ({ ...session, rows: change(session.rows) }))

/** `list` with `item` changed by `change`; one the list lacks is added (as `change` makes it) after the nearest item before it
 * in `order`, the live order of the ids. Idempotent for a change that sets values. */
function upsert<T extends { id: string }>(list: T[], item: T, order: readonly string[], change: (current: T) => T): T[] {
  const at = list.findIndex((entry) => entry.id === item.id)
  if (at >= 0) return list.map((entry, index) => index === at ? change(entry) : entry)
  const index = order.indexOf(item.id)
  const before = index < 0 ? undefined : order.slice(0, index).reverse().find((id) => list.some((entry) => entry.id === id))
  const where = before ? list.findIndex((entry) => entry.id === before) + 1 : index < 0 ? list.length : 0
  return [...list.slice(0, where), change(item), ...list.slice(where)]
}

// ---- the stitch -------------------------------------------------------------------------------

/** The stitched video appears while it is made, is ready, or fails; every other media item just lands (a first frame comes with its row). */
function diffStitch(a: MediaItem[], b: MediaItem[]): ScratchBeat[] {
  if (a === b) return []
  const beats: ScratchBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const order = b.map((item) => item.id)
  for (const item of b) {
    if (item.origin.by !== 'stitch') continue
    const old = before.get(item.id) ?? null
    if (old === item) continue
    const base: MediaItem = { ...item, state: 'running', file: null, error: null }
    const put = (change: (current: MediaItem) => MediaItem): Commit => (shown) => ({ ...shown, media: upsert(shown.media, base, order, change) })
    let state: MediaItem['state'] | null = old?.state ?? null
    if (!old && item.state === 'running') {
      beats.push({ id: `stitch+:${item.id}`, kind: 'stitch-started', media: item.id, budgetMs: 1200, commit: put((current) => current) })
      state = 'running'
    }
    if (state !== 'ready' && item.state === 'ready') beats.push({ id: `stitch=:${item.id}`, kind: 'stitched', media: item.id, budgetMs: 1000, commit: put(() => item) })
    else if (state !== 'failed' && item.state === 'failed') beats.push({ id: `stitch!:${item.id}`, kind: 'stitch-failed', media: item.id, budgetMs: 800, commit: put((current) => ({ ...current, state: 'failed', error: item.error })) })
  }
  return beats
}

// ---- the rows ---------------------------------------------------------------------------------

const TEXT_FIELDS = ['style', 'soundscape', 'music', 'summary'] as const

/** Each field, shot, speaker list and dialogue line written in a row; the raw override set or cleared. */
function diffWords(row: string, a: H3Words, b: H3Words, putWords: (change: (words: H3Words) => H3Words) => Commit): ScratchBeat[] {
  if (a === b) return []
  const beats: ScratchBeat[] = []
  for (const field of TEXT_FIELDS) {
    if (a[field] === b[field]) continue
    const value = b[field]
    beats.push({ id: `words~${row}:${field}`, kind: 'words', row, part: field, sound: field === 'soundscape' || field === 'music', target: R.field(row, field), fallback: R.prompt(row), budgetMs: 1500, commit: putWords((words) => ({ ...words, [field]: value })) })
  }
  if (!same(a.embeddings, b.embeddings)) {
    const embeddings = b.embeddings
    beats.push({ id: `words~${row}:embeddings`, kind: 'words', row, part: 'embeddings', sound: false, target: R.field(row, 'embeddings'), fallback: R.prompt(row), budgetMs: 1200, commit: putWords((words) => ({ ...words, embeddings })) })
  }
  if (!same(a.speakers, b.speakers)) {
    const speakers = b.speakers
    beats.push({ id: `words~${row}:speakers`, kind: 'words', row, part: 'speakers', sound: true, target: R.field(row, 'speakers'), fallback: R.prompt(row), budgetMs: 1500, commit: putWords((words) => ({ ...words, speakers })) })
  }
  const shots = new Map(a.shots.map((shot) => [shot.id, shot]))
  const shotOrder = b.shots.map((shot) => shot.id)
  b.shots.forEach((shot, index) => {
    const old = shots.get(shot.id)
    if (old && same(old, shot)) return
    beats.push({
      id: `words~${row}:shot:${shot.id}`, kind: 'words', row, part: old ? 'shot' : 'shot+', sound: false,
      target: R.shot(row, index + 1), fallback: R.prompt(row), budgetMs: 1500,
      commit: putWords((words) => ({ ...words, shots: upsert(words.shots, shot, shotOrder, () => shot) })),
    })
  })
  const lines = new Map(a.lines.map((line) => [line.id, line]))
  const lineOrder = b.lines.map((line) => line.id)
  b.lines.forEach((line, index) => {
    const old = lines.get(line.id)
    if (old && same(old, line)) return
    beats.push({
      id: `lines~${row}:${line.id}`, kind: 'lines', row, line: line.id, index, added: !old, budgetMs: 1800,
      commit: putWords((words) => ({ ...words, lines: upsert(words.lines, line, lineOrder, () => line) })),
    })
  })
  if (a.raw !== b.raw) {
    const raw = b.raw
    beats.push({ id: `words~${row}:raw`, kind: 'raw', row, set: raw !== null, budgetMs: 1500, commit: putWords((words) => ({ ...words, raw })) })
  }
  return beats
}

/**
 * The string's rows: one joins (its card appears empty, then its words are written, its picture put on, its length set), one
 * leaves (tossed), the choice of take lands after the takes. A row first seen is diffed against an empty one.
 */
function diffRows(a: ScratchStaged, b: ScratchStaged): ScratchBeat[] {
  if (a.session.rows === b.session.rows) return []
  const beats: ScratchBeat[] = []
  const before = new Map(a.session.rows.map((row) => [row.id, row]))
  const after = new Set(b.session.rows.map((row) => row.id))
  const order = b.session.rows.map((row) => row.id)
  b.session.rows.forEach((row, index) => {
    const old = before.get(row.id) ?? null
    if (old === row) return
    // a new row lands as `addRow` makes it (empty words, the session's length, a new seed, the sound carried on); what differs is acted out
    const base: ScratchRow = { ...row, words: emptyWords(row.words.shots[0]?.id), first: null, chosenTakeId: null, seconds: b.session.video.seconds, seed: null, carryAudio: true, carryRefs: true }
    const put = (change: (current: ScratchRow) => ScratchRow): Commit => (shown) => putRows(shown, (rows) => upsert(rows, base, order, change))
    const putWords = (change: (words: H3Words) => H3Words): Commit => put((current) => ({ ...current, words: change(current.words) }))
    if (!old) beats.push({ id: `row+:${row.id}`, kind: 'row-added', row: row.id, number: index + 1, budgetMs: 1200, commit: put((current) => current) })
    const was = old ?? base
    beats.push(...diffWords(row.id, was.words, row.words, putWords))
    if (was.first !== row.first) {
      const picture = row.first ? b.media.find((item) => item.id === row.first) : undefined
      beats.push({
        id: `first~${row.id}:${row.first ?? 'none'}`, kind: 'first', row: row.id, media: row.first, label: picture?.label ?? 'a picture', budgetMs: 1500,
        commit: (shown) => {
          const next = put((current) => ({ ...current, first: row.first }))(shown)
          return picture && !next.media.some((item) => item.id === picture.id) ? { ...next, media: [...next.media, picture] } : next
        },
      })
    }
    const setup = (part: 'seconds' | 'seed' | 'audio' | 'refs', where: Where, change: Commit) => beats.push({ id: `row~${row.id}:${part}`, kind: 'row-setup', row: row.id, part, ...where, budgetMs: 1200, commit: change })
    if (was.seconds !== row.seconds) setup('seconds', { target: R.length(row.id), fallback: R.row(row.id) }, put((current) => ({ ...current, seconds: row.seconds })))
    if (was.seed !== row.seed) setup('seed', { target: R.seed(row.id), fallback: R.row(row.id) }, put((current) => ({ ...current, seed: row.seed })))
    if (old && was.carryAudio !== row.carryAudio) setup('audio', { target: R.carry(row.id), fallback: R.row(row.id) }, put((current) => ({ ...current, carryAudio: row.carryAudio })))
    if (old && was.carryRefs !== row.carryRefs) setup('refs', { target: R.carryRefs(row.id), fallback: R.row(row.id) }, put((current) => ({ ...current, carryRefs: row.carryRefs })))
  })
  for (const old of a.session.rows) {
    if (after.has(old.id)) continue
    beats.push({ id: `row-:${old.id}`, kind: 'row-removed', row: old.id, number: a.session.rows.indexOf(old) + 1, budgetMs: 1000, commit: (shown) => putRows(shown, (rows) => rows.filter((item) => item.id !== old.id)) })
  }
  return beats
}

/** A row settling on a take (after the takes, so the take is on the page): its card, else the row's player. */
function diffChoices(a: ScratchStaged, b: ScratchStaged): ScratchBeat[] {
  const beats: ScratchBeat[] = []
  const before = new Map(a.session.rows.map((row) => [row.id, row]))
  for (const row of b.session.rows) {
    const take = row.chosenTakeId
    if (!take || before.get(row.id)?.chosenTakeId === take) continue
    beats.push({
      id: `chosen~${row.id}:${take}`, kind: 'chosen', row: row.id, take, number: b.takes.find((item) => item.id === take)?.number ?? null, budgetMs: 1000,
      commit: (shown) => putRows(shown, (rows) => rows.map((item) => item.id === row.id ? { ...item, chosenTakeId: take } : item)),
    })
  }
  return beats
}

// ---- takes ------------------------------------------------------------------------------------

/**
 * Each take's change: queued (its card appears), ready, failed, deleted. A take starting to run is no beat (Bit's ambient work
 * shows it), it just lands. A take first seen finished still plays queued and ready in turn.
 */
function diffTakes(a: ScratchTake[], b: ScratchTake[]): ScratchBeat[] {
  if (a === b) return []
  const beats: ScratchBeat[] = []
  const before = new Map(a.map((take) => [take.id, take]))
  const after = new Set(b.map((take) => take.id))
  const order = b.map((take) => take.id)
  for (const take of [...b].sort((x, y) => x.number - y.number)) {
    const old = before.get(take.id) ?? null
    if (old === take) continue
    const ref: TakeRef = { take: take.id, number: take.number, row: take.rowId }
    // the card as it first shows: waiting in the queue, nothing made yet
    const base: ScratchTake = { ...take, state: 'queued', error: null, recipe: null, seconds: null, kept: false, judgement: null, timings: { queuedAt: take.timings.queuedAt, startedAt: null, finishedAt: null }, files: { poster: false, last: false, sheet: false } }
    const put = (change: (current: ScratchTake) => ScratchTake): Commit => (shown) => ({ ...shown, takes: upsert(shown.takes, base, order, change) })
    let state: TakeState | null = old?.state ?? null
    if (!old) {
      beats.push({ id: `take+:${take.id}`, kind: 'take-queued', ...ref, budgetMs: 1200, commit: put((current) => current) })
      state = 'queued'
    }
    if (state === 'queued' && take.state === 'running') {
      beats.push(sync(`take~run:${take.id}`, put((current) => ({ ...current, state: 'running', recipe: take.recipe, timings: { ...current.timings, startedAt: take.timings.startedAt } }))))
      state = 'running'
    }
    if (state !== 'ready' && take.state === 'ready') beats.push({ id: `take=:${take.id}`, kind: 'take-ready', ...ref, budgetMs: 800, commit: put(() => take) })
    else if (state !== null && !failed(state) && failed(take.state)) beats.push({ id: `take!:${take.id}`, kind: 'take-failed', ...ref, budgetMs: 800, commit: put((current) => ({ ...current, state: take.state, error: take.error, timings: take.timings })) })
  }
  for (const old of a) {
    if (after.has(old.id)) continue
    beats.push({ id: `take-:${old.id}`, kind: 'take-deleted', take: old.id, number: old.number, row: old.rowId, budgetMs: 1000, commit: (shown) => ({ ...shown, takes: shown.takes.filter((item) => item.id !== old.id) }) })
  }
  return beats
}

// ---- what is left -----------------------------------------------------------------------------

/** Items of one list that the beats left different from the live ones (a label, a reorder, a removal) land as syncs, after the
 * beats that act. */
function settleList<T extends { id: string }>(tag: string, end: T[], live: T[], set: (shown: ScratchStaged, list: T[]) => ScratchStaged, get: (shown: ScratchStaged) => T[]): ScratchBeat[] {
  if (end === live) return []
  const out: ScratchBeat[] = []
  const order = live.map((item) => item.id)
  const liveIds = new Set(order)
  const endIds = new Set(end.map((item) => item.id))
  for (const item of live) {
    const current = end.find((entry) => entry.id === item.id)
    if (current && same(current, item)) continue
    out.push(sync(`${tag}~:${item.id}`, (shown) => set(shown, upsert(get(shown), item, order, () => item))))
  }
  for (const item of end) {
    if (liveIds.has(item.id)) continue
    out.push(sync(`${tag}-:${item.id}`, (shown) => set(shown, get(shown).filter((entry) => entry.id !== item.id))))
  }
  const kept = order.filter((id) => endIds.has(id)), was = end.map((item) => item.id).filter((id) => liveIds.has(id))
  if (!same(kept, was)) {
    const rank = (item: T) => { const at = order.indexOf(item.id); return at < 0 ? Infinity : at }
    out.push(sync(`${tag}:order`, (shown) => set(shown, [...get(shown)].sort((x, y) => rank(x) - rank(y)))))
  }
  return out
}

/** Whatever the beats leave different from the live state lands after them: the session's other fields (name, video settings,
 * rules), a row change no beat carries (a move), the media and takes that need a label, a removal or a reorder. */
function settle(a: ScratchStaged, b: ScratchStaged, beats: ScratchBeat[]): ScratchBeat[] {
  const end = beats.reduce((shown, beat) => beat.commit(shown), a)
  const out: ScratchBeat[] = []
  const { rows, ...meta } = b.session
  const { rows: rowsWas, ...metaWas } = end.session
  if (!same(metaWas, meta)) out.push(sync('session~', (shown) => putSession(shown, (session) => ({ ...session, ...meta }))))
  if (!same(rowsWas, rows)) out.push(sync('rows~', (shown) => putRows(shown, () => rows)))
  out.push(
    ...settleList('media', end.media, b.media, (shown, media) => ({ ...shown, media }), (shown) => shown.media),
    ...settleList('take', end.takes, b.takes, (shown, takes) => ({ ...shown, takes }), (shown) => shown.takes),
  )
  return out
}

/**
 * What changed from `a` (what the view shows, plus the beats still to land) to `b` (the live session), as beats in the order
 * Bit performs them: the rows (one joins, is written, gets its picture), the takes, the choice among them, the stitch; whatever
 * no beat carries lands last. Every commit sets values rather than adding to them, so it is idempotent and lands in any state
 * of the view.
 */
export function diffScratch(a: ScratchStaged, b: ScratchStaged): ScratchBeat[] {
  if (a === b) return []
  const beats: ScratchBeat[] = [
    ...diffRows(a, b),
    ...diffTakes(a.takes, b.takes),
    ...diffChoices(a, b),
    ...diffStitch(a.media, b.media),
  ]
  return [...beats, ...settle(a, b, beats)]
}

/** The target of the card a take lives on (its row's takes), for beats that fly to a take. */
export const takeWhere = (take: { take: string; row: string | null }): Where => ({ target: T.take(take.take), fallback: take.row ? R.row(take.row) : R.rows })
