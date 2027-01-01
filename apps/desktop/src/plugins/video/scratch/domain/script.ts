import { askedSize, clipsFor } from '~/lib/video/asked'
import { garmentsNamed } from '../../scripts/domain/clothes'
import { H3_CONTINUE_FRAMES, H3_FPS, H3_SECONDS, H3_WORDS_PER_SECOND, h3SpeechBudget, h3SpokenWords, h3Warnings } from '~/lib/video/h3'
import { shotSentences } from '~/lib/video/h3-prompt'
import type { H3Line, H3Words } from '~/lib/video/types'
import type { ScratchScript, ScratchSession, ScratchTake, ScriptAsked, ScriptCast, ScriptRow } from '../contracts/types'
import { applyChange, type ChangeContext } from './changes'
import { emptyWords } from './defaults'
import { castNames, contentWords, retold, storySentences, tellsOf } from './story'
import { eventsTime, fitSeconds, GARMENT_SECONDS, longestRow, QUIET_END, quietStart, runningSeconds, SLACK_SECONDS, type RowTime } from './timing'
import { dressWords, startsScene, wardrobeProblems, wardrobeRows, type RowWardrobe } from './wardrobe'

/**
 * The Writer's script (contracts/types.ts `ScratchScript`; the Writer is Bit's subagent, server/agent/writer.ts): each script row as
 * the H3 words it lays out to, the checks a script passes before Bit sees it, and laying it out on the string's rows. Script
 * row N is the string's row N.
 */

/** H3's shots in one clip (contracts/validation.ts). */
const SHOTS_MAX = 12
/** The least time between two cuts, and between a cut and either end of its row, in seconds. */
const CUT_GAP = 1

/** A text as a sentence that ends on its stop, so the next one starts a sentence of its own. */
const asSentence = (text: string) => {
  const trimmed = text.trim()
  return !trimmed || /[.!?]["'”’)]?$/.test(trimmed) ? trimmed : `${trimmed}.`
}
const clip = (text: string, length = 120) => text.length > length ? `${text.slice(0, length - 1)}…` : text
const round = (value: number) => Math.round(value * 100) / 100
const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/**
 * A script row as H3 words: shot 1 opens on where everyone is (`opens`, then `dress`: what they wear, from the record), a cut
 * starts a shot at its time with its new view, the actions go into their shot in order, and each line sits after the sentences of
 * its shot before it (`H3Line.after`), so H3 reads speech and action in playback order instead of every line after the whole shot.
 */
export function scriptRowWords(row: ScriptRow, dress: string | null = null): Pick<H3Words, 'shots' | 'lines' | 'soundscape' | 'music'> {
  const shots: { at: number; text: string }[] = [{ at: 0, text: [asSentence(row.opens), dress?.trim() ?? ''].filter(Boolean).join(' ') }]
  const lines: H3Line[] = []
  for (const event of row.events) {
    if (event.kind === 'cut') {
      shots.push({ at: event.at, text: asSentence(event.text) })
      continue
    }
    const shot = shots.at(-1)!
    if (event.kind === 'action') {
      shot.text = [shot.text, asSentence(event.text)].filter(Boolean).join(' ')
      continue
    }
    lines.push({
      id: crypto.randomUUID(), speaker: event.speaker, language: event.language.trim() || 'English', words: event.words.trim(), shot: shots.length,
      voiceover: event.voiceover, action: event.action.trim(), after: shotSentences(shot.text).length,
    })
  }
  return { shots: shots.map((shot) => ({ id: crypto.randomUUID(), at: shot.at, text: shot.text })), lines, soundscape: row.soundscape.trim(), music: row.music.trim() }
}

/** One row of the string as the checks read it: its shots' texts, its beat, where it really ends (its take's last frame, else its ends), whether it has takes and its length. */
export type StringRowFacts = { texts: string[]; beat: string; ends: string; takes: boolean; seconds?: number }

/**
 * What a script is checked against: the most rows a script holds, the string's rows as they are, the most frames the video
 * engine's card runs well (the longest row) and whether the workspace allows adult content (the adult rule).
 */
export type ScriptChecks = { rowsMax: number; string: readonly StringRowFacts[]; maxFrames?: number; adult?: boolean }

/** A script row's length: its own when the Writer states one (on the grid), else what its events take; what they take; whether they need more than the longest row. */
export type RowLength = { seconds: number; stated: boolean; time: RowTime; needs: number; over: boolean; continued: boolean }

/** How long script row `index` runs and what its events take (domain/timing.ts): each garment its wardrobe changes is an action of its own. */
export function rowLength(script: Pick<ScratchScript, 'cast' | 'rows'>, index: number, wardrobe: readonly RowWardrobe[] = wardrobeRows(script), maxFrames?: number): RowLength {
  const row = script.rows[index]!
  const continued = !startsScene(row, index)
  const items = (wardrobe[index]?.during ?? []).flatMap((change) => [...change.off, ...change.on]).map((name) => ({ name: name.trim() })).filter((item) => item.name)
  const time = eventsTime(row.events, continued, (text) => garmentsNamed(text, items).length)
  const fit = fitSeconds(time.total, maxFrames)
  const stated = typeof row.seconds === 'number' && Number.isFinite(row.seconds)
  return { seconds: stated ? fitSeconds(row.seconds!, maxFrames).seconds : fit.seconds, stated, time, needs: fit.seconds, over: fit.over, continued }
}

/** What a row's time is made of, in words: "actions 9 s, lines 4.2 s, a cut 1 s, quiet 3 s". */
const timeWords = (time: RowTime) => [
  time.actions ? `actions ${round(time.actions)} s` : '', time.lines ? `lines ${round(time.lines)} s` : '', time.cuts ? `cuts ${round(time.cuts)} s` : '', `quiet ${round(time.quiet)} s`,
].filter(Boolean).join(', ')

/** The texts a row tells its story in: a kept row's shots as the string has them, else its opening, actions and cuts. */
const storyTexts = (row: ScriptRow, facts: StringRowFacts | undefined) => row.keep ? facts?.texts ?? [] : [row.opens, ...row.events.flatMap((event) => event.kind === 'line' ? [] : [event.text])]

/**
 * What keeps a script from laying out into a story that moves on, one sentence each with its row: rows the string needs, the
 * cast, each row's beat, cause, opening and ending, its cuts, its lines (a cast voice that is seen when it speaks on screen, an
 * action that is not an action event again), everyone named acting being seen, H3's own warnings on the words it would get
 * (speech over the row's budget, quoted speech, "no music"), a beat that happened before, and a row that tells an earlier one again.
 * Planned rows that are not written yet are not checked; with `only` just those rows are (the cast and the row counts are the
 * plan's, checked by `planProblems`).
 */
export function scriptProblems(script: ScratchScript, checks: ScriptChecks, only?: { from: number; to: number }): string[] {
  const problems: string[] = []
  const { rows } = script
  if (!rows.length) return ['The script has no rows.']
  const lastWithTake = lastWithTakeOf(checks.string)
  if (!only && rows.length > checks.rowsMax) problems.push(`The script has ${rows.length} rows; a string holds at most ${checks.rowsMax}.`)
  if (!only && rows.length < lastWithTake) problems.push(`Rows 1 to ${lastWithTake} of the string have takes: the script keeps each of them (keep) or rewrites it, so it has at least ${lastWithTake} rows.`)
  // `only` (row numbers from 1): the rows a batch wrote are checked, every earlier row is read; a planned row is not written yet
  const checked = (index: number) => rows[index]!.written && (!only || (index + 1 >= only.from && index + 1 <= only.to))

  if (!only) problems.push(...castProblems(script.cast))
  const names = castNames(script.cast)
  const nameOf = new Map(script.cast.map((voice) => [voice.id, voice.name.trim()]))
  const wardrobe = wardrobeRows(script)
  const longest = longestRow(checks.maxFrames)
  const seen = (row: ScriptRow, who: string) => Boolean(who) && row.inFrame.some((item) => item.trim().toLowerCase() === who.toLowerCase())

  for (const [index, row] of rows.entries()) {
    const at = `Row ${index + 1}`
    if (!checked(index)) continue
    if (row.keep) {
      if (index >= checks.string.length) problems.push(`${at} keeps a row the string does not have: write it instead.`)
      continue
    }
    if (!row.beat.trim()) problems.push(`${at} has no beat: the one new thing that happens in it.`)
    if (index > 0 && !row.cause.trim()) problems.push(`${at} has no cause: what in row ${index} makes its beat happen.`)
    const scene = startsScene(row, index)
    if (index > 0 && !row.opens.trim()) problems.push(scene ? `${at} opens a new scene and has no opens: the new place, the light and everyone as they stand there, in full.` : `${at} has no opens: one short sentence of where everyone is as it starts, where row ${index} ends.`)
    if (!row.ends.trim()) problems.push(`${at} has no ends: where it leaves everyone, a settled moment the next row carries on from.`)
    if (!row.events.some((event) => event.kind !== 'cut')) problems.push(`${at} has no events: what happens in it, in order.`)

    // the row runs as long as what happens in it: never squeezed, never stretched
    const length = rowLength(script, index, wardrobe, checks.maxFrames)
    const seconds = length.seconds
    const fix = `give it seconds=${length.needs}, or leave seconds out and it runs what its events take`
    if (length.over) problems.push(`${at}'s events take about ${round(length.time.total)} s (${timeWords(length.time)}): more than the longest row runs (${longest} s). Split it into two rows, each its own beat.`)
    else if (length.stated && length.time.total > seconds + 0.25) problems.push(`${at} runs ${round(seconds)} s but its events take about ${round(length.time.total)} s (${timeWords(length.time)}): ${fix}.`)
    else if (length.stated && seconds > length.needs + SLACK_SECONDS) problems.push(`${at} runs ${round(seconds)} s but its events take only about ${round(length.time.total)} s: H3 stretches them into slow motion. ${fix.charAt(0).toUpperCase()}${fix.slice(1)}.`)
    const spoken = h3SpokenWords({ lines: row.events.flatMap((event) => event.kind === 'line' ? [{ words: event.words }] : []) as H3Line[] })
    const budget = h3SpeechBudget(seconds, length.continued)
    if (spoken > budget) {
      const needs = fitSeconds(spoken / H3_WORDS_PER_SECOND + quietStart(length.continued) + QUIET_END, checks.maxFrames)
      problems.push(`${at}'s lines say ${spoken} words: its ${round(seconds)} s hold about ${budget} (${H3_WORDS_PER_SECOND} a second, quiet at the start and the end). ${needs.over ? 'Split it into two rows, or cut words.' : `Give it seconds=${Math.max(needs.seconds, length.needs)}, or cut words.`}`)
    }
    problems.push(...wardrobeProblems(script, index, wardrobe, { adult: checks.adult === true, longest, garmentSeconds: GARMENT_SECONDS, quiet: quietStart(length.continued) + QUIET_END }))

    let last = 0
    let cuts = 0
    for (const event of row.events) {
      if (event.kind !== 'cut') continue
      cuts++
      if (!event.text.trim()) problems.push(`${at}'s cut at ${round(event.at)} s does not say what it cuts to.`)
      if (event.at < last + CUT_GAP || event.at > seconds - CUT_GAP) problems.push(`${at}'s cut at ${round(event.at)} s: cuts go in order, at least ${CUT_GAP} s apart and from the row's start and end (it runs ${round(seconds)} s). A new place or a jump in time is a new scene (a row of its own), never a cut.`)
      last = Math.max(last, event.at)
    }
    if (cuts + 1 > SHOTS_MAX) problems.push(`${at} has ${cuts + 1} shots; a row holds at most ${SHOTS_MAX}.`)

    const actions = row.events.flatMap((event) => event.kind === 'action' ? [new Set(contentWords(event.text, names))] : [])
    for (const [count, event] of row.events.flatMap((item) => item.kind === 'line' ? [item] : []).entries()) {
      const line = `${at}, line ${count + 1}`
      if (!nameOf.has(event.speaker)) problems.push(`${line}: ${event.speaker} is not in the cast.`)
      if (!event.words.trim()) problems.push(`${line} has no words.`)
      const who = nameOf.get(event.speaker) || event.speaker
      if (!event.voiceover && !seen(row, who) && !seen(row, event.speaker)) problems.push(`${line}: ${who} speaks on screen but is not in in_frame.`)
      const doing = contentWords(event.action, names)
      if (doing.length && actions.some((words) => tellsOf(doing, words, 2))) problems.push(`${line}'s action ("${clip(event.action, 80)}") is an action event again: write it once, as the line's action or as an action.`)
    }
    for (const voice of script.cast) {
      const name = voice.name.trim()
      if (!name || seen(row, name) || seen(row, voice.id)) continue
      const named = new RegExp(`\\b${escapeRegExp(name)}\\b`, 'i')
      if (row.events.some((event) => event.kind === 'action' && named.test(event.text))) problems.push(`${at}: ${name} acts but is not in in_frame.`)
    }
    const words: H3Words = { ...emptyWords(), ...scriptRowWords(row, dressWords(script, index, wardrobe)), style: script.style }
    // the speech budget is checked above with the seconds that fix it
    for (const warning of h3Warnings({ seconds, continueFrom: length.continued ? { key: 'above', audio: true } : null }, words)) if (!warning.startsWith('The lines say')) problems.push(`${at}: ${warning}`)
  }

  for (const [index, row] of rows.entries()) {
    if (index === 0 || row.keep || !checked(index)) continue
    const beat = contentWords(row.beat, names)
    const twin = beat.length >= 3 ? rows.slice(0, index).findIndex((item, at) => tellsOf(beat, new Set(contentWords(item.keep ? checks.string[at]?.beat ?? item.beat : item.beat, names)), 3)) : -1
    if (twin >= 0) problems.push(`Rows ${twin + 1} and ${index + 1} have the same beat: row ${index + 1} needs the next thing that happens, never the same thing again.`)
    const earlier = storySentences(rows.slice(0, index).map((item, at) => ({ row: at + 1, texts: storyTexts(item, checks.string[at]) })), names)
    const above = rows[index - 1]!
    // a new scene is a new start: its opening describes the new place and everyone in full, and only its events are held to the story so far
    const scene = startsScene(row, index)
    const start = scene ? '' : above.keep ? checks.string[index - 1]?.ends ?? '' : above.ends
    const texts = scene && !row.keep ? row.events.flatMap((event) => event.kind === 'line' ? [] : [event.text]) : storyTexts(row, checks.string[index])
    for (const told of retold(texts, earlier, [start], names)) {
      problems.push(`Row ${index + 1} tells row ${told.row} again: "${clip(told.sentence)}" H3 plays every action it is told, so it happens again: say only where everyone is, then what happens next.`)
    }
  }
  problems.push(...runningProblems(script, checks, wardrobe))
  return problems
}

/**
 * The running time the request asked for against the rows' seconds, once every row is written: each row's seconds (a kept row's
 * as the string has it), less the frames a continued row repeats of the row above. Under nine tenths of it, or over a fifth more.
 */
export function runningProblems(script: ScratchScript, checks: ScriptChecks, wardrobe: readonly RowWardrobe[] = wardrobeRows(script)): string[] {
  const asked = script.asked?.seconds
  if (!asked || !script.rows.length || unwrittenRows(script).length) return []
  const rows = script.rows.map((row, index) => ({
    seconds: row.keep ? checks.string[index]?.seconds ?? H3_SECONDS.default : rowLength(script, index, wardrobe, checks.maxFrames).seconds,
    continued: !startsScene(row, index),
  }))
  const total = runningSeconds(rows, H3_CONTINUE_FRAMES / H3_FPS)
  if (total < asked * 0.9) return [`The script runs ${durationWords(total)} in all (its rows' seconds, less what each continued row repeats); the request says ${durationWords(asked)}. Add the moments that are missing and the steps between them, each a row of its own with the seconds its beat needs; never stretch a row past its events.`]
  if (total > asked * 1.2) return [`The script runs ${durationWords(total)} in all; the request says ${durationWords(asked)}. Leave out the least needed rows, or fold small steps together; never squeeze a row below what its events take.`]
  return []
}

/** The last row of the string with a take (numbered from 1), 0 when none has. */
const lastWithTakeOf = (string: readonly StringRowFacts[]) => string.reduce((last, row, index) => row.takes ? index + 1 : last, 0)

/** What keeps the cast from voicing the string: ids S1…, each once, with a name and a voice sentence. */
export function castProblems(cast: readonly ScriptCast[]): string[] {
  const problems: string[] = []
  const ids = new Set<string>()
  for (const voice of cast) {
    if (!/^S\d{1,2}$/.test(voice.id)) problems.push(`"${voice.id}" is not a voice id: voices are S1, S2, S3…`)
    else if (ids.has(voice.id)) problems.push(`${voice.id} is in the cast twice.`)
    ids.add(voice.id)
    if (!voice.name.trim()) problems.push(`${voice.id} has no name: the name the shots call them by.`)
    const who = `${voice.id}${voice.name.trim() ? ` (${voice.name.trim()})` : ''}`
    if (!voice.voice.trim()) problems.push(`${who} has no voice sentence.`)
    // a voice never seen ("off screen") wears nothing anyone sees
    if (!voice.wears && !/\boff[- ]screen\b/i.test(voice.voice)) problems.push(`${who} has no wears: what they wear when the story starts, a short list of garments ("green apron", "white blouse", "black jeans").`)
    if (voice.age !== undefined && voice.age !== null && !(Number.isInteger(voice.age) && voice.age >= 0 && voice.age <= 150)) problems.push(`${who}'s age is not a whole number of years.`)
  }
  return problems
}

// ---- the plan ---------------------------------------------------------------------------------

/** Requests that carry the script on (or Auto's): they leave the concept as it is. */
const CARRY_ON = /^\W*(?:ok(?:ay)?\W+|yes\W+|now\W+|please\W+)*(?:continue|carry on|go on|keep going|finish|write the rest|do the rest|the rest|rest of|next rows?)\b/i

/**
 * The concept a script answers: the user's request that started the plan, whole up to `max` characters; a later request that only
 * carries on (`carriesOn`, or Auto's) leaves it as it is, one that says more about the story is added to it, newest last, so
 * nothing the user said is lost. Over `max`, the oldest words are kept and the newest, and the middle goes.
 */
export function conceptOf(before: string | null, request: string, max: number, carriesOn: boolean): string {
  const said = request.trim()
  const had = (before ?? '').trim()
  if (!said || carriesOn || CARRY_ON.test(said) || had.includes(said)) return had || said.slice(0, max)
  const joined = had ? `${had}\n\n${said}` : said
  if (joined.length <= max) return joined
  const half = Math.floor((max - 3) / 2)
  return `${joined.slice(0, half)} … ${joined.slice(-half)}`
}

const durationWords = (seconds: number) => {
  if (seconds < 60) return plural(Math.round(seconds), 'second')
  const minutes = Math.floor(seconds / 60)
  const rest = Math.round(seconds - minutes * 60)
  return `${plural(minutes, 'minute')}${rest ? ` ${rest} s` : ''}`
}
const plural = (count: number, word: string) => `${count} ${count === 1 ? word : `${word}s`}`

/** No ceiling of its own: the most rows a string holds is checked apart. */
export const MANY_ROWS = 9999

/** The rows a stated size asks for, from one text; null when it states none. */
function sizeOf(text: string, rowSeconds: number, telling: number): ScriptAsked | null {
  const size = askedSize(text)
  const [count, unit] = size.videos ? [size.videos, 'video'] as const : size.scenes ? [size.scenes, 'scene'] as const : size.shots ? [size.shots, 'shot'] as const : [null, ''] as const
  if (count) {
    if (count.atMost) return { least: 1, most: count.count, why: `the request says at most ${plural(count.count, unit)}` }
    if (count.more) {
      const rows = telling + count.count
      return { least: rows, most: rows, why: `the request says ${count.count} more ${count.count === 1 ? unit : `${unit}s`} after the ${plural(telling, 'row')} the string tells` }
    }
    // a number of videos is the number of rows; scenes and shots are a floor, since one scene or shot may take several rows
    if (unit !== 'video') return { least: count.count, most: MANY_ROWS, why: `the request says ${plural(count.count, unit)}` }
    return { least: count.count, most: count.count, why: `the request says ${plural(count.count, unit)}` }
  }
  if (size.seconds) {
    // each row runs as long as its events: the rows' seconds together are held to the running time once the script is whole
    const least = clipsFor(size.seconds, Math.min(H3_SECONDS.max, rowSeconds * 2))
    const most = clipsFor(size.seconds, rowSeconds)
    return { least, most: most + Math.max(1, Math.round(most * 0.15)), seconds: size.seconds, why: `the request says ${durationWords(size.seconds)}; each row runs as long as its events (new rows ${round(rowSeconds)} s), and the rows' seconds together are held to it` }
  }
  return null
}

/**
 * How many rows the script has, read in code from the user's words (lib/video/asked.ts): a number of videos, rows, clips, scenes or
 * shots is that many rows (`more`: on top of the `telling` rows the string already tells; "at most" a ceiling), a running time as
 * many rows of `rowSeconds` as it takes and up to about 15% more. This turn's request first; one that states nothing keeps the
 * size the script before was held to (`before`), else the concept's (every earlier request); none stated: null, the Writer decides.
 */
export function askedRows(input: { request: string; concept: string; rowSeconds: number; telling: number; before: ScriptAsked | null }): ScriptAsked | null {
  return sizeOf(input.request, input.rowSeconds, input.telling) ?? input.before ?? sizeOf(input.concept, input.rowSeconds, input.telling)
}

/** A plan as `plan_script` hands it in: one beat per row of the whole story, the rows of the string kept as they are, the cast, and the rows that open a new scene. */
export type ScriptPlan = { beats: readonly string[]; keep: readonly number[]; cast: readonly ScriptCast[]; newScenes?: readonly number[] }

/** What a plan is checked against: the most rows a script holds, the string's rows and the size the request asked. */
export type PlanChecks = { rowsMax: number; string: readonly StringRowFacts[]; asked: ScriptAsked | null }

/**
 * What keeps a plan from being the whole story asked for, one sentence each: the size the request asked, the most rows a string
 * holds, the rows with takes, kept rows the string has, every beat a sentence of its own, no beat twice, the cast.
 */
export function planProblems(plan: ScriptPlan, checks: PlanChecks): string[] {
  const count = plan.beats.length
  if (!count) return ['The plan has no rows: one beat sentence per row, every row of the story in order.']
  const problems: string[] = []
  if (checks.asked) {
    const { least, most, why } = checks.asked
    if (count < least) problems.push(`The plan has ${plural(count, 'row')}; ${why}, so it has ${least === most ? least : `at least ${least}`} rows. Add the moments the request names that are missing and the steps between them (getting there, a reaction, a detail, a consequence), each a beat of its own, never the same beat again.`)
    else if (count > most) problems.push(`The plan has ${plural(count, 'row')}; ${why}, so it has ${least === most ? most : `at most ${most}`} rows.`)
  }
  if (count > checks.rowsMax) problems.push(`The plan has ${count} rows; a string holds at most ${checks.rowsMax}.`)
  const lastWithTake = lastWithTakeOf(checks.string)
  if (count < lastWithTake) problems.push(`Rows 1 to ${lastWithTake} of the string have takes: the plan keeps each of them (keep) or plans it again, so it has at least ${lastWithTake} rows.`)
  const kept = new Set(plan.keep)
  for (const number of kept) {
    if (number < 1 || number > count) problems.push(`keep names row ${number}; the plan has rows 1 to ${count}.`)
    else if (number > checks.string.length) problems.push(`Row ${number} keeps a row the string does not have: plan its beat instead.`)
  }
  problems.push(...castProblems(plan.cast))
  const names = castNames(plan.cast)
  const beatOf = (index: number) => kept.has(index + 1) ? checks.string[index]?.beat ?? '' : plan.beats[index]!.trim()
  for (const index of plan.beats.keys()) {
    if (kept.has(index + 1)) continue
    const beat = beatOf(index)
    if (beat.split(/\s+/).filter(Boolean).length < 3) {
      problems.push(beat ? `Row ${index + 1}'s beat ("${clip(beat, 60)}") is not a sentence: one sentence of the one new thing that happens in it.` : `Row ${index + 1} has no beat: one sentence of the one new thing that happens in it.`)
      continue
    }
    const words = contentWords(beat, names)
    const twin = index > 0 && words.length >= 3 ? plan.beats.slice(0, index).findIndex((_, at) => tellsOf(words, new Set(contentWords(beatOf(at), names)), 3)) : -1
    if (twin >= 0) problems.push(`Rows ${twin + 1} and ${index + 1} have the same beat: row ${index + 1} needs the next thing that happens, never the same thing again.`)
  }
  return problems
}

/** A script row with only its beat: planned, not written yet. */
export const plannedRow = (beat: string, newScene = false): ScriptRow => ({ keep: false, written: false, beat, cause: '', opens: '', ends: '', inFrame: [], events: [], soundscape: '', music: '', ...newScene ? { newScene } : {} })

/**
 * The plan's rows: a kept row as the string has it (its beat and ends), every other row planned with its beat; a row whose beat is
 * word for word one the script before had keeps what was written for it (the same place first, else anywhere), so a longer or
 * revised plan throws no written row away.
 */
export function plannedRows(before: readonly ScriptRow[], plan: Pick<ScriptPlan, 'beats' | 'keep' | 'newScenes'>, string: readonly StringRowFacts[]): ScriptRow[] {
  const kept = new Set(plan.keep)
  // the plan's new scenes, when it names them, mark those rows (row 1 always opens one); else a row keeps what was written for it
  const scenes = plan.newScenes ? new Set(plan.newScenes.filter((number) => number > 1)) : null
  const used = new Set<number>()
  const same = (at: number, beat: string) => !used.has(at) && Boolean(before[at]) && !before[at]!.keep && before[at]!.beat.trim() === beat
  return plan.beats.map((text, index) => {
    if (kept.has(index + 1)) return { ...plannedRow(string[index]?.beat ?? ''), keep: true, written: true, ends: string[index]?.ends ?? '' }
    const beat = text.trim()
    const at = same(index, beat) ? index : before.findIndex((_, other) => same(other, beat))
    if (at < 0) return plannedRow(beat, scenes?.has(index + 1) === true)
    used.add(at)
    const { newScene: _was, ...reused } = before[at]!
    const scene = scenes ? scenes.has(index + 1) : before[at]!.newScene === true
    return { ...reused, beat, ...scene ? { newScene: true } : {} }
  })
}

/** The script's rows that are planned and not written yet, by number from 1. */
export const unwrittenRows = (script: Pick<ScratchScript, 'rows'>) => script.rows.flatMap((row, index) => !row.keep && !row.written ? [index + 1] : [])

/** Row numbers in words: "13 to 40", "4", "3, 5 and 9 to 12". */
export function rowsWords(numbers: readonly number[]): string {
  const runs: string[] = []
  for (let at = 0; at < numbers.length;) {
    let end = at
    while (end + 1 < numbers.length && numbers[end + 1] === numbers[end]! + 1) end++
    runs.push(end > at ? `${numbers[at]} to ${numbers[end]}` : String(numbers[at]))
    at = end + 1
  }
  return runs.length > 1 ? `${runs.slice(0, -1).join(', ')} and ${runs.at(-1)}` : runs[0] ?? ''
}

/** Bit's call that hands the rest of the script back to the Writer. */
export const continueCall = (script: Pick<ScratchScript, 'rows'>) => `write_script(task="Continue the script: write rows ${rowsWords(unwrittenRows(script))}.", wait=true)`

/** The Writer's next call: the next `batch` rows from the first that is not written, or null when the script is whole. */
export function nextWrite(script: Pick<ScratchScript, 'rows'>, batch: number): { from: number; to: number; call: string } | null {
  const [from] = unwrittenRows(script)
  if (from === undefined) return null
  const to = Math.min(script.rows.length, from + Math.max(1, batch) - 1)
  return { from, to, call: `write_rows(from=${from}, rows=[...])` }
}

/** How far the script is written, in a line: "40 rows planned · 15 written". */
export function scriptProgress(script: Pick<ScratchScript, 'rows'>): { planned: number; written: number; left: number[] } {
  const left = unwrittenRows(script)
  return { planned: script.rows.length, written: script.rows.length - left.length, left }
}

/**
 * Bit's note when he stops while the script is not done, for a turn that worked on it (`worked`): rows planned and not written
 * go back to the Writer with the exact call, a whole script not laid out is laid out; null otherwise.
 */
export function scriptPending(script: ScratchScript | null, worked: boolean): string | null {
  if (!script || !worked) return null
  const left = unwrittenRows(script)
  if (left.length) {
    return `The script is not whole: ${script.rows.length} rows are planned and rows ${rowsWords(left)} are not written yet. Hand them back now: ${continueCall(script)}, then apply_script(). Do not reply before every row is written and laid out.`
  }
  if (script.appliedAt === null) return 'The script is whole and not laid out on the rows yet. Lay it out now: apply_script(). Then tell the user the story.'
  return null
}

/** The row a problem is about (the later one of "Rows 2 and 5 …"), or null. */
export function problemRow(problem: string): number | null {
  const pair = /^Rows (\d+) and (\d+)\b/.exec(problem)
  if (pair) return Number(pair[2])
  const one = /^Row (\d+)\b/.exec(problem)
  return one ? Number(one[1]) : null
}

/** What laying out the script did, by row number. */
export type ScriptLayout = {
  rows: number
  /** Rows whose words, beat, ends, length or new-scene mark were written. */
  wrote: number[]
  /** Rows the script keeps as they are. */
  kept: number[]
  /** Rows planned and not written yet: laid out with their beat only. */
  planned: number[]
  /** Rows added for it. */
  added: number[]
  /** Rows past the script that were removed (nothing was made of them). */
  removed: number
  /** Rows past the script that stay because they have takes. */
  left: number[]
  /** Written rows that have takes from their old words: rendered again, from the top down. */
  renderAgain: number[]
  /** The string's voices after it ("S1 June"). */
  cast: string[]
}

/** The words a comparison reads: what the prompt says, without ids. */
export const wordsKey = (words: Pick<H3Words, 'shots' | 'lines' | 'soundscape' | 'music' | 'raw'> & { style?: string }) => JSON.stringify({
  shots: words.shots.map((shot, index) => [index ? round(shot.at) : 0, shot.text.trim()]),
  lines: words.lines.map((line) => [line.speaker, line.words.trim(), (line.action ?? '').trim(), line.shot, line.after ?? null, line.voiceover, line.language.trim()]),
  soundscape: words.soundscape.trim(), music: words.music.trim(), raw: words.raw, style: words.style?.trim() ?? null,
})

/**
 * The script laid out on the string: the cast becomes the string's voices (with any a kept row still speaks with), script row N
 * writes row N's words (with what everyone wears where it opens a scene or someone's clothes changed, from the record), beat,
 * ends, length (its own, else what its events take) and whether it opens a new scene (`fresh`) (rows are added as needed; a kept row stays as it is; a planned row that is not written yet
 * gets its beat and nothing else, so every row of the story is on the page; a row whose words would not change is left alone, so a
 * revision rewrites only the rows it changed), and rows past the script are removed when nothing was made of
 * them, else left for the user. Nothing renders.
 */
export function layOutScript(session: ScratchSession, takes: readonly ScratchTake[], now: number, context: ChangeContext = {}): { session: ScratchSession; layout: ScriptLayout } {
  const script = session.script
  if (!script?.rows.length) throw new Error('There is no script to lay out yet: write_script writes one.')
  const layout: ScriptLayout = { rows: script.rows.length, wrote: [], kept: [], planned: [], added: [], removed: 0, left: [], renderAgain: [], cast: [] }
  const withTakes = new Set(takes.flatMap((take) => take.rowId ? [take.rowId] : []))
  const kept = (index: number) => script.rows[index]!.keep && index < session.rows.length

  const speaking = new Set(script.rows.flatMap((_row, index) => kept(index) ? session.rows[index]!.words.lines.map((line) => line.speaker) : []))
  const cast = [
    ...script.cast.map(({ id, name, voice }) => ({ id, name, voice })),
    ...session.cast.filter((speaker) => speaking.has(speaker.id) && !script.cast.some((voice) => voice.id === speaker.id)),
  ]
  let next = applyChange(session, { kind: 'cast', cast }, context)
  const wardrobe = wardrobeRows(script)
  layout.cast = next.cast.map((speaker) => `${speaker.id}${speaker.name ? ` ${speaker.name}` : ''}`)

  for (const [index, row] of script.rows.entries()) {
    let target = next.rows[index]
    if (!target) {
      next = applyChange(next, { kind: 'addRow' }, context)
      target = next.rows.at(-1)!
      layout.added.push(index + 1)
    }
    if (kept(index)) {
      layout.kept.push(index + 1)
      // a kept row keeps its words; its place in the story is written when it had none
      const spine = { ...!target.beat.trim() && row.beat.trim() ? { beat: row.beat } : {}, ...!target.ends.trim() && row.ends.trim() ? { ends: row.ends } : {} }
      if (Object.keys(spine).length) next = applyChange(next, { kind: 'row', rowId: target.id, row: spine }, context)
      continue
    }
    if (!row.written) {
      // planned only: the row holds its beat until it is written (a beat that changed takes the old ending with it)
      layout.planned.push(index + 1)
      const beat = row.beat.trim()
      if (target.beat.trim() !== beat) next = applyChange(next, { kind: 'row', rowId: target.id, row: { beat, ...target.beat.trim() ? { ends: '' } : {} } }, context)
      continue
    }
    // one look for the string: row 1 says it and the rows below take it (`rowStyle`); a script without one leaves the styles
    const style = script.style.trim() ? { style: index === 0 ? script.style.trim() : '' } : {}
    const words = { ...scriptRowWords(row, dressWords(script, index, wardrobe)), speakers: [], raw: null, ...style }
    // each row runs as long as what happens in it; a row that opens a new scene is a fresh row (it continues nothing)
    const seconds = rowLength(script, index, wardrobe, context.maxFrames).seconds
    const fresh = index > 0 && row.newScene === true
    const same = wordsKey({ ...words }) === wordsKey({ ...target.words, ...'style' in style ? {} : { style: undefined } }) && target.beat === row.beat.trim() && target.ends === row.ends.trim()
      && Math.abs(target.seconds - seconds) < 0.005 && (index === 0 || (target.fresh === true) === fresh)
    if (same) continue
    next = applyChange(next, { kind: 'row', rowId: target.id, row: { words: { ...target.words, ...words }, beat: row.beat, ends: row.ends, seconds, ...index > 0 && (target.fresh === true) !== fresh ? { fresh } : {} } }, context)
    layout.wrote.push(index + 1)
    if (withTakes.has(target.id)) layout.renderAgain.push(index + 1)
  }

  const past = next.rows.slice(script.rows.length)
  for (const row of past) {
    if (withTakes.has(row.id)) continue
    next = applyChange(next, { kind: 'removeRow', rowId: row.id }, context)
    layout.removed++
  }
  const staying = new Set(past.filter((row) => withTakes.has(row.id)).map((row) => row.id))
  layout.left = next.rows.flatMap((row, index) => staying.has(row.id) ? [index + 1] : [])
  return { session: { ...next, script: { ...script, appliedAt: now } }, layout }
}
