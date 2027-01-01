import * as v from 'valibot'
import { H3_WORDS_PER_SECOND } from '~/lib/video/h3'
import { processSingleton } from '~/server/process-singleton'
import { videoLimits } from '~/server/video/limits'
import { defineTool, errorText, once, useConfiguredTool, type AgentToolResult, type JsonValue } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import type { ScratchScript, ScratchView, ScriptAsked, ScriptCast, ScriptEvent, ScriptRow, WardrobeChange } from '../../contracts/types'
import { TOOLSETS, WRITER } from '../../contracts/targets'
import { askedRows, conceptOf, continueCall, nextWrite, planProblems, plannedRows, problemRow, rowLength, rowsWords, scriptProblems, unwrittenRows, type StringRowFacts, MANY_ROWS } from '../../domain/script'
import { longestRow } from '../../domain/timing'
import { wardrobeRows, wornWords, type RowWardrobe, adultRuleProblems, isAdultRuleProblem } from '../../domain/wardrobe'
import { adultAllowed, binOf, clip, lengthWords, norm, pictureWord, rowInputs, takeEnding, Teach, voiceWord } from './handles'
import { AUTO_REQUEST, BRACES, helpers } from './tools'

/**
 * Bit's script writer (agent doc toolsets/video-writer): a subagent of his turn, on his model, that writes the whole string's
 * story for MiniMax H3 as one script: a logline, the cast with their looks and voices, and one row per row of the string with its
 * beat, what causes it, where it opens and ends, who is seen and its events in playback order. Bit hands it the user's request
 * (`write_script`, Conductor's start tool) and lays the script out on the rows with `apply_script`; nothing renders.
 *
 * The script is planned whole, then written in pieces, so a forty-row concept never has to fit one answer. Its tools:
 * `read_string` (the string, the concept and the size it asks, the plan with what is written, the next call), `plan_script` (every
 * row's beat in order, checked in code by domain/script.ts `planProblems`: the size the request states, no beat twice, the cast)
 * and `write_rows` (at most `script.batch` rows a call, checked by `scriptProblems` on those rows; saved after every batch, so the
 * page shows rows landing). Each goes back with what to fix at most `script.tries` times (a plan a turn, a batch per its first
 * row), then is kept with the problems left. The Writer is there only while the catalog offers its tools and `/tools` has not
 * turned them off.
 */

/** The turns (their request's message id) that worked on the script: Bit's pending note (toolsets.ts) holds them to it until it is whole. */
export const scriptWorked = processSingleton('video-scratch.script-worked', () => new Set<string>())

type Subagent = Awaited<ReturnType<NonNullable<Toolset['subagents']>>>[number]

const DOC = 'toolsets/video-writer'

/** The Writer as Bit's helper: its instructions and the words of Bit's two tools for it (Conductor makes the tools). */
export function writerSubagents(context: ToolsetContext): Subagent[] {
  const offered = context.catalog.toolsets.find((entry) => entry.id === TOOLSETS.scratch)?.tools[WRITER.start] === true
  if (!offered || !context.tools.has('read_string') || !context.tools.has('plan_script') || !context.tools.has('write_rows')) return []
  const policy = context.policies.video.scratch.script
  return [{
    id: WRITER.id, label: WRITER.label,
    instructions: context.docs.render(DOC, 'Instructions', { rows_max: policy.rowsMax, batch: policy.batch, ...BRACES }),
    start: { name: WRITER.start, description: context.docs.render(DOC, `Tool: ${WRITER.start}`, BRACES) },
    report: { name: WRITER.report, description: context.docs.render(DOC, `Tool: ${WRITER.report}`, BRACES) },
    waiting: context.docs.text(DOC, 'Waiting').trim(),
    unreported: context.docs.text(DOC, 'No report').trim(),
    finished: context.docs.text(DOC, 'Finished').trim(),
  }]
}

/** A script event as the Writer writes it: `do` an action, `say` a line (with its `speaker`, `action`, `language`, `voiceover`), `cut_at` a cut and `to` what it shows. */
type EventInput = { do?: string; speaker?: string; action?: string; say?: string; language?: string; voiceover?: boolean; cut_at?: number; to?: string }

/** The script's events for the Writer to read back (a revision copies what stays): the same shape `write_rows` takes. */
function eventOut(event: ScriptEvent, nameOf: (id: string) => string): Record<string, JsonValue> {
  if (event.kind === 'action') return { do: event.text }
  if (event.kind === 'cut') return { cut_at: event.at, to: event.text }
  return { speaker: nameOf(event.speaker), ...event.action ? { action: event.action } : {}, say: event.words, ...event.language !== 'English' ? { language: event.language } : {}, ...event.voiceover ? { voiceover: true } : {} }
}

/** A wardrobe change as `write_rows` takes it. */
const changeOut = (change: WardrobeChange): Record<string, JsonValue> => ({ who: change.who, ...change.off.length ? { off: change.off } : {}, ...change.on.length ? { on: change.on } : {}, ...change.where?.trim() ? { where: change.where } : {} })

/** A script row in full, in the shape `write_rows` takes, with the seconds it runs and what everyone wears as it opens. */
function rowOut(script: ScratchScript, index: number, nameOf: (id: string) => string, wardrobe: readonly RowWardrobe[], maxFrames: number | undefined): Record<string, JsonValue> {
  const row = script.rows[index]!
  const number = index + 1
  const worn = wornWords(script, index, wardrobe)
  const scene: Record<string, JsonValue> = index > 0 && row.newScene === true ? { new_scene: true } : {}
  if (row.keep) return { row: number, keep: true, ...row.beat.trim() ? { beat: row.beat } : {} }
  if (!row.written) return { row: number, beat: row.beat, written: false, ...scene, ...worn ? { wears_at_start: worn } : {} }
  const length = rowLength(script, index, wardrobe, maxFrames)
  return {
    row: number, beat: row.beat, cause: row.cause, ...scene, ...worn ? { wears_at_start: worn } : {}, opens: row.opens, ends: row.ends, in_frame: row.inFrame,
    events: row.events.map((event) => eventOut(event, nameOf)), ...row.wardrobe?.length ? { wardrobe: row.wardrobe.map(changeOut) } : {}, soundscape: row.soundscape, music: row.music,
    seconds: length.seconds, ...length.stated ? {} : { seconds_from: 'its events' },
  }
}

/** A list given as a list or as one comma-separated text, trimmed. */
const listOf = (value: string | readonly string[] | undefined): string[] => (typeof value === 'string' ? value.split(',') : value ?? []).map((item) => item.trim()).filter(Boolean)

/** "3-5", "7" or "3 to 5" as row numbers from 1; null when it names none. */
export function rowRange(text: string | undefined): { from: number; to: number } | null {
  const match = /^\s*(\d{1,3})\s*(?:(?:-|–|to)\s*(\d{1,3}))?\s*$/.exec(text ?? '')
  if (!match) return null
  const from = Number(match[1])
  const to = match[2] ? Number(match[2]) : from
  return from >= 1 && to >= from ? { from, to } : null
}

/** The rows of the string that tell something (a beat, words or a take): a size asked as "more" comes on top of them. */
const tellingRows = (view: ScratchView) => Math.max(view.session.script?.rows.length ?? 0, view.session.rows.reduce((last, row, index) =>
  row.beat.trim() || row.words.raw?.trim() || row.words.shots.some((shot) => shot.text.trim()) || view.takes.some((take) => take.rowId === row.id) ? index + 1 : last, 0))

/** The concept and the size it asks, as this turn reads them: Auto's own requests carry the script on and state nothing. */
function conceptNow(view: ScratchView, request: string, maxChars: number): { concept: string; asked: ScriptAsked | null } {
  const auto = request.startsWith(AUTO_REQUEST)
  const before = view.session.script
  const concept = conceptOf(before?.request ?? null, auto ? '' : request, maxChars, auto)
  const asked = askedRows({ request: auto ? '' : request, concept, rowSeconds: view.session.video.seconds, telling: tellingRows(view), before: before?.asked ?? null })
  return { concept, asked }
}

const askedWords = (asked: ScriptAsked) => `${asked.least === asked.most ? asked.least : asked.most >= MANY_ROWS ? `at least ${asked.least}` : `${asked.least === 1 ? 'up' : asked.least} to ${asked.most}`} rows: ${asked.why}`

/**
 * The string as the Writer reads it: the concept and this turn's request, the size asked, the string's rows (compact unless they
 * have takes, there is no script, or `detail` names them), the cast, the budgets, the rules, and the script as a plan (each row's
 * beat and ends, written or not; in full only the last two written rows, or the rows `detail` names) with the next call.
 */
function stringOut(view: ScratchView, request: string, maxChars: number, batch: number, detail: { from: number; to: number } | null, maxFrames: number | undefined): Record<string, JsonValue> {
  const { session, media, takes } = view
  const seconds = session.video.seconds
  const bin = binOf(media)
  const first = session.rows[0]?.first ? bin.find((entry) => entry.item.id === session.rows[0]!.first) : undefined
  const script = session.script
  const nameOf = (id: string) => script?.cast.find((voice) => voice.id === id)?.name || session.cast.find((voice) => voice.id === id)?.name || id
  const inDetail = (number: number) => detail !== null && number >= detail.from && number <= detail.to
  const { concept, asked } = conceptNow(view, request, maxChars)
  const written = script ? script.rows.flatMap((row, index) => row.written && !row.keep ? [index + 1] : []) : []
  const full = new Set(detail ? [] : written.slice(-2))
  const next = script ? nextWrite(script, batch) : null
  const wardrobe = script ? wardrobeRows(script) : []
  return {
    concept: clip(concept, maxChars),
    ...request.trim() && request.trim() !== concept.trim() ? { this_request: clip(request, 4000) } : {},
    size_asked: asked ? askedWords(asked) : 'none stated: you decide, and every moment the concept names gets its rows',
    string: {
      rows: session.rows.length, length: `each row runs as long as what happens in it, from 4 s to ${lengthWords(longestRow(maxFrames))}; new rows start at ${lengthWords(seconds)}`,
      speech: `about ${H3_WORDS_PER_SECOND} spoken words a second of a row: no words in its first second (two on a row that continues the row above, which replays there) or its last second`,
      row_1_opens: first ? `on ${pictureWord(first)}` : 'from words alone',
      ...session.rules.length ? { rules: session.rules.map((rule) => rule.text) } : {},
    },
    rows: session.rows.map((row, index) => {
      const made = takes.some((take) => take.rowId === row.id && take.state === 'ready')
      const real = takeEnding(row, takes)
      const inputs = rowInputs(view, row, index + 1)
      const compact = { row: index + 1, has_takes: made, seconds: row.seconds, ...row.fresh ? { new_scene: true } : {}, ...row.beat.trim() ? { beat: row.beat } : {}, ...row.ends.trim() ? { ends: row.ends } : {}, ...real ? { its_take_really_ends_on: real } : {}, ...inputs.length ? { inputs } : {} }
      if (script && !made && !inDetail(index + 1)) return compact
      const said = row.words.lines.filter((line) => line.words.trim()).map((line) => `${nameOf(line.speaker)}${line.action?.trim() ? `, ${line.action.trim()},` : ''}: ${line.words.trim()}`)
      return { ...compact, shots: row.words.shots.map((shot) => shot.text).filter((text) => text.trim()), ...said.length ? { lines: said } : {} }
    }),
    cast: session.cast.map((speaker) => voiceWord(speaker, 300)),
    script: script ? {
      version: script.version, logline: script.logline, style: script.style,
      cast: script.cast.map((voice) => ({ id: voice.id, name: voice.name, ...typeof voice.age === 'number' ? { age: voice.age } : {}, look: voice.look, voice: voice.voice, ...voice.wears ? { wears: voice.wears } : {} })),
      planned: script.rows.length, written: script.rows.length - unwrittenRows(script).length,
      rows: script.rows.map((row, index): Record<string, JsonValue> => {
        if (full.has(index + 1) || inDetail(index + 1)) return rowOut(script, index, nameOf, wardrobe, maxFrames)
        if (row.keep) return { row: index + 1, keep: true }
        // where everyone's clothes stand as the row opens, so a task that carries on or revises knows it without reading every row
        const worn = wornWords(script, index, wardrobe)
        return {
          row: index + 1, beat: clip(row.beat, 200), ...index > 0 && row.newScene ? { new_scene: true } : {}, ...row.written && row.ends.trim() ? { ends: clip(row.ends, 200) } : {},
          ...row.written ? { seconds: rowLength(script, index, wardrobe, maxFrames).seconds } : {}, ...worn ? { wears_at_start: worn } : {}, written: row.written,
        }
      }),
      ...script.problems.length ? { problems_kept: script.problems.slice(0, 20) } : {},
      next: next ? `Rows ${rowsWords(unwrittenRows(script))} are planned and not written: ${next.call} with rows ${next.from} to ${next.to}.` : 'Every row is written: the script is whole.',
    } : null,
    ...!script ? { next: 'plan_script(logline="...", beats=["...", "..."]): every row of the story, one beat each, in order.' } : {},
  }
}

/** The string's rows as the script's checks read them (domain/script.ts `StringRowFacts`). */
const factsOf = (view: ScratchView): StringRowFacts[] => view.session.rows.map((row) => ({
  texts: row.words.shots.map((shot) => shot.text), beat: row.beat, ends: takeEnding(row, view.takes) ?? row.ends,
  takes: view.takes.some((take) => take.rowId === row.id && take.state === 'ready'), seconds: row.seconds,
}))


/** Registers the Writer's tools (offered to it alone) and Bit's `apply_script`. */
export function registerWriter(context: ToolsetContext) {
  const { sessionId, service, load, tool, record, limits } = helpers(context, TOOLSETS.scratch)
  const text = v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars)))
  const name = v.pipe(v.string(), v.trim(), v.maxLength(limits.labelChars))
  const worked = () => { if (context.messageId) scriptWorked.add(context.messageId) }
  /** The Writer's tool: offered to it alone, worded by its doc, idempotent per call; a Teach becomes `{ ok: false, error, fix }`. */
  const writerTool = <T extends v.GenericSchema>(definition: Omit<Parameters<typeof defineTool<T>>[0], 'description' | 'agent'>) => useConfiguredTool(context, TOOLSETS.scratch, defineTool<T>({
    ...definition, agent: WRITER.id, description: context.docs.render(DOC, `Tool: ${definition.name}`, { batch: context.policies.video.scratch.script.batch, ...BRACES }),
    run: (call) => once(context, call.toolCallId, async (): Promise<AgentToolResult> => {
      try { return await definition.run(call) } catch (error) {
        if (error instanceof Teach) return { output: { ok: false, error: error.message, fix: error.fix } }
        throw error
      }
    }),
  }))
  writerTool({
    name: 'read_string', input: v.strictObject({ rows: v.optional(v.pipe(v.string(), v.maxLength(20))) }),
    run: async ({ data }) => {
      const detail = rowRange(data.rows)
      if (data.rows?.trim() && !detail) throw new Teach(`rows is a row or a range of rows: "3-5" or "7".`, 'read_string(rows="3-5")')
      const policy = context.policies.video.scratch.script
      return { output: { ok: true, ...stringOut(await load(), context.request, limits.longTextChars, policy.batch, detail, (await videoLimits()).maxFrames) } }
    },
  })

  const event = v.strictObject({
    do: text, speaker: v.optional(name), action: text, say: text, language: v.optional(name), voiceover: v.optional(v.boolean()),
    cut_at: v.optional(v.pipe(v.number(), v.minValue(0), v.maxValue(30))), to: text,
  })
  const save = async (script: ScratchScript) => {
    try { await service().change(sessionId, { kind: 'script', script }) } catch (error) { throw new Teach(errorText(error), 'read_string()') }
    worked()
  }

  // a plan with problems goes back this many times a turn, then it is kept with them
  let plansBack = 0
  writerTool({
    name: 'plan_script',
    input: v.strictObject({
      logline: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars)),
      style: text,
      cast: v.optional(v.pipe(v.array(v.strictObject({
        id: v.optional(name), name, age: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(150))), look: text, voice: text,
        wears: v.optional(v.union([v.pipe(v.array(name), v.maxLength(24)), name])),
      })), v.maxLength(8))),
      beats: v.pipe(v.array(v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars))), v.minLength(1), v.maxLength(200)),
      keep: v.optional(v.pipe(v.array(v.pipe(v.number(), v.integer())), v.maxLength(200))),
      new_scenes: v.optional(v.pipe(v.array(v.pipe(v.number(), v.integer())), v.maxLength(200))),
    }),
    run: async ({ data }) => {
      const view = await load()
      const before = view.session.script
      const policy = context.policies.video.scratch.script
      const cast: ScriptCast[] = data.cast
        ? data.cast.map((voice, index) => ({
          id: voice.id?.trim().toUpperCase() || `S${index + 1}`, name: voice.name, ...voice.age !== undefined ? { age: voice.age } : {}, look: voice.look ?? '', voice: voice.voice ?? '',
          ...voice.wears !== undefined ? { wears: listOf(voice.wears) } : {},
        }))
        : before?.cast ?? []
      const keep = [...new Set(data.keep ?? [])]
      const facts = factsOf(view)
      const { concept, asked } = conceptNow(view, context.request, limits.longTextChars)
      const problems = planProblems({ beats: data.beats, keep, cast }, { rowsMax: policy.rowsMax, string: facts, asked })
      if (problems.length && plansBack < policy.tries) {
        plansBack++
        return {
          output: {
            ok: false, problems, ...asked ? { size_asked: askedWords(asked) } : {},
            note: `Not kept yet. Fix every problem and call plan_script again with every row's beat, in order. ${policy.tries - plansBack} more ${policy.tries - plansBack === 1 ? 'try' : 'tries'}, then it is kept with what is left.`,
          },
        }
      }
      const rows = plannedRows(before?.rows ?? [], { beats: data.beats.slice(0, policy.rowsMax), keep, ...data.new_scenes ? { newScenes: data.new_scenes } : {} }, facts)
      // a new cast (an age, what someone wears) is held against the rows already written: the adult rule is never kept
      const barred = adultRuleProblems({ cast, rows }, await adultAllowed())
      if (barred.length) {
        return {
          output: {
            ok: false, problems: barred.slice(0, 20),
            note: 'Not kept, and it will not be kept as it is however often it is sent: with this cast, rows already written leave someone bare who is not stated to be 18 or over (or the workspace does not allow adult content). Keep the cast as it was, or plan again and rewrite those rows so they stay covered.',
          },
        }
      }
      const script: ScratchScript = {
        version: (before?.version ?? 0) + 1, at: Date.now(), request: concept, asked, logline: data.logline, style: data.style ?? before?.style ?? '',
        cast, rows, problems: problems.slice(0, 60), appliedAt: null,
      }
      await save(script)
      const left = unwrittenRows(script)
      const next = nextWrite(script, policy.batch)
      const reused = rows.flatMap((row, index) => row.written && !row.keep ? [index + 1] : [])
      context.record({ kind: 'words', label: `Planned the script (v${script.version})`, status: 'done', detail: `${rows.length} row${rows.length === 1 ? '' : 's'}: ${clip(data.logline, 70)}`, imageId: null, targetId: sessionId, agent: WRITER.id })
      return {
        output: {
          ok: true, version: script.version, rows: rows.length, ...asked ? { size_asked: askedWords(asked) } : {}, ...reused.length ? { kept_what_was_written: rowsWords(reused) } : {},
          ...problems.length ? { problems_kept: problems } : {},
          note: next
            ? `Planned: ${rows.length} rows, rows ${rowsWords(left)} not written yet. Write them now, at most ${policy.batch} a call, in order: ${next.call} with rows ${next.from} to ${next.to}. Do not report before every row is written.`
            : `Every row is written already: the script is whole. Report to Bit now: the logline, then one line per row with its beat${problems.length ? ', and the problems kept' : ''}.`,
        },
      }
    },
  })

  // a batch with problems goes back this many times (by its first row), then it is kept with them
  const batchesBack = new Map<number, number>()
  writerTool({
    name: 'write_rows',
    input: v.strictObject({
      from: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200)),
      rows: v.pipe(v.array(v.strictObject({
        keep: v.optional(v.boolean()), beat: text, cause: text, new_scene: v.optional(v.boolean()), opens: text, ends: text,
        in_frame: v.optional(v.union([v.pipe(v.array(name), v.maxLength(12)), name])),
        events: v.optional(v.pipe(v.array(event), v.maxLength(40))),
        wardrobe: v.optional(v.pipe(v.array(v.strictObject({
          who: name, off: v.optional(v.union([v.pipe(v.array(name), v.maxLength(12)), name])), on: v.optional(v.union([v.pipe(v.array(name), v.maxLength(12)), name])), where: text,
        })), v.maxLength(12))),
        soundscape: text, music: text, seconds: v.optional(v.pipe(v.number(), v.minValue(1), v.maxValue(60))),
      })), v.minLength(1), v.maxLength(200)),
    }),
    run: async ({ data }) => {
      const view = await load()
      const script = view.session.script
      const policy = context.policies.video.scratch.script
      if (!script) throw new Teach('There is no plan yet: plan every row\'s beat first.', 'plan_script(logline="...", beats=["...", "..."])')
      const count = script.rows.length
      // a call with more rows than a batch holds keeps its first ones (never thrown away whole: the model wrote them) and says so
      const sent = data.rows.length
      const batchRows = data.rows.slice(0, policy.batch)
      const to = data.from + batchRows.length - 1
      if (data.from > count || to > count) throw new Teach(`The plan has ${count} rows: these rows go past it. Write rows up to ${count}, or plan_script again with more beats.`, `write_rows(from=${Math.min(data.from, count)}, rows=[...])`)
      const [first] = unwrittenRows(script)
      if (first !== undefined && data.from > first) throw new Teach(`Row ${first} is not written yet: write the rows in order.`, `write_rows(from=${first}, rows=[...])`)
      const cast = script.cast
      // a speaker by the name the shots use or by id
      const idOf = (who: string) => cast.find((voice) => norm(voice.id) === norm(who) || (voice.name && norm(voice.name) === norm(who)))?.id ?? who.trim()
      const events = (items: readonly EventInput[], row: number): ScriptEvent[] => items.flatMap((item, at): ScriptEvent[] => {
        const found: ScriptEvent[] = []
        if (item.cut_at !== undefined) found.push({ kind: 'cut', at: item.cut_at, text: item.to ?? '' })
        if (item.do?.trim()) found.push({ kind: 'action', text: item.do })
        if (item.say !== undefined) found.push({ kind: 'line', speaker: idOf(item.speaker ?? ''), action: item.action ?? '', words: item.say, language: item.language || 'English', voiceover: item.voiceover === true })
        if (!found.length) throw new Teach(`Row ${row}, event ${at + 1} says nothing: an event is an action (do), a line (speaker and say) or a cut (cut_at and to).`, `write_rows(from=${data.from}, rows=[{"beat": "...", "events": [{"do": "June wipes the counter."}]}])`)
        return found
      })
      const rows = [...script.rows]
      for (const [at, input] of batchRows.entries()) {
        const index = data.from - 1 + at
        const planned = script.rows[index]!
        // a kept row stays as it is when the batch says so (or says nothing of it)
        if (planned.keep && (input.keep === true || !input.events?.length)) continue
        // a new scene as the plan marked it unless the row says otherwise; its seconds when stated (else what its events take)
        const scene = index > 0 && (input.new_scene ?? planned.newScene === true)
        const wardrobe = (input.wardrobe ?? []).map((change): WardrobeChange => ({ who: change.who, off: listOf(change.off), on: listOf(change.on), ...change.where?.trim() ? { where: change.where.trim() } : {} }))
          .filter((change) => change.off.length || change.on.length)
        rows[index] = {
          keep: false, written: true, beat: input.beat?.trim() || planned.beat, cause: input.cause ?? '', opens: input.opens ?? '', ends: input.ends ?? '',
          inFrame: (Array.isArray(input.in_frame) ? input.in_frame : (input.in_frame ?? '').split(',')).map((item) => item.trim()).filter(Boolean),
          events: events(input.events ?? [], index + 1), soundscape: input.soundscape ?? '', music: input.music ?? '',
          ...input.seconds !== undefined ? { seconds: Math.min(15, Math.max(4, input.seconds)) } : {}, ...scene ? { newScene: true } : {}, ...wardrobe.length ? { wardrobe } : {},
        }
      }
      const merged: ScratchScript = { ...script, rows }
      const problems = scriptProblems(merged, { rowsMax: policy.rowsMax, string: factsOf(view), maxFrames: (await videoLimits()).maxFrames, adult: await adultAllowed() }, { from: data.from, to })
      // the adult rule is never kept, however many times the rows are sent
      const barred = problems.filter(isAdultRuleProblem)
      if (barred.length) {
        return {
          output: {
            ok: false, problems: barred.slice(0, 20),
            note: `Not kept, and these rows will not be kept as they are however often they are sent. Write rows ${data.from} to ${to} so that nobody is left bare who the cast does not state is 18 or over, and nobody at all while the workspace does not allow adult content; then call write_rows(from=${data.from}, rows=[...]) again.`,
          },
        }
      }
      const back = batchesBack.get(data.from) ?? 0
      if (problems.length && back < policy.tries) {
        batchesBack.set(data.from, back + 1)
        return {
          output: {
            ok: false, problems: problems.slice(0, 20), ...problems.length > 20 ? { more_problems: problems.length - 20 } : {},
            note: `Not kept yet. Fix every problem and call write_rows(from=${data.from}, rows=[...]) again with these ${batchRows.length} rows (rows that were right stay as they were). ${policy.tries - back - 1} more ${policy.tries - back - 1 === 1 ? 'try' : 'tries'}, then they are kept with what is left.`,
          },
        }
      }
      // the problems kept are each row's latest: this batch's replace what its rows had
      const kept = [...new Set([...script.problems.filter((problem) => { const row = problemRow(problem); return row === null || row < data.from || row > to }), ...problems])].slice(0, 60)
      const saved: ScratchScript = { ...merged, at: Date.now(), problems: kept, appliedAt: null }
      await save(saved)
      const left = unwrittenRows(saved)
      const next = nextWrite(saved, policy.batch)
      const range = to > data.from ? `rows ${data.from} to ${to}` : `row ${data.from}`
      context.record({ kind: 'words', label: `Wrote ${range} of the script`, status: 'done', detail: `${count - left.length} of ${count} written`, imageId: null, targetId: sessionId, agent: WRITER.id })
      const ends = rows[to - 1]!.keep ? factsOf(view)[to - 1]?.ends ?? '' : rows[to - 1]!.ends
      return {
        output: {
          ok: true, wrote: range, written: `${count - left.length} of ${count}`, ...sent > batchRows.length ? { not_read: `The call held ${sent} rows; a call holds at most ${policy.batch}, so only ${range} were read. Send the rest in the next call.` } : {}, ...ends.trim() && next ? { [`row_${to}_ends`]: ends } : {},
          ...problems.length ? { problems_kept: problems } : {},
          note: next
            ? `Kept. Rows ${rowsWords(left)} are planned and not written. Write the next ones now: ${next.call} with rows ${next.from} to ${next.to}. Do not report before every row is written.`
            : `Kept. Every row is written: the script is whole (${count} rows). Now report to Bit: the logline, then one line per row with its beat${saved.problems.length ? ', and the problems kept' : ''}. Bit lays it out on the rows (apply_script).`,
        },
      }
    },
  })

  // Bit's own tool: the script laid out on the rows
  tool({
    name: 'apply_script', input: v.strictObject({}),
    run: async () => {
      const view = await load()
      const script = view.session.script
      if (!script) throw new Teach('There is no script yet: hand the user\'s request to the Writer first.', `${WRITER.start}(task="Write the script: ...", wait=true)`)
      let done: Awaited<ReturnType<ReturnType<typeof service>['applyScript']>>
      try { done = await service().applyScript(sessionId) } catch (error) { throw new Teach(errorText(error), 'read_scratch()') }
      const { layout } = done
      worked()
      record('row', `Laid out the script (v${script.version})`, `${layout.rows} row${layout.rows === 1 ? '' : 's'}${layout.planned.length ? `, ${layout.planned.length} planned only` : ''}`)
      return {
        output: {
          ok: true, version: script.version, rows: layout.rows, wrote: layout.wrote, ...layout.kept.length ? { kept: layout.kept } : {}, ...layout.added.length ? { added: layout.added } : {},
          ...layout.planned.length ? { planned_not_written: rowsWords(layout.planned) } : {},
          ...layout.removed ? { removed_rows: layout.removed } : {}, ...layout.left.length ? { rows_past_the_script_with_takes: layout.left } : {},
          ...layout.renderAgain.length ? { takes_from_old_words: layout.renderAgain } : {}, cast: layout.cast,
          ...script.problems.length ? { problems_kept: script.problems } : {},
          note: [
            'Nothing renders yet.',
            layout.planned.length ? `Rows ${rowsWords(layout.planned)} are planned and not written: they hold their beat only. Hand them back now: ${continueCall(script)}, then apply_script() again. The script is whole only when every row is written; do not answer the user before.` : '',
            layout.renderAgain.length ? `Rows ${layout.renderAgain.join(', ')} have takes from their old words: render them again from the top down when the user wants the video.` : '',
            layout.left.length ? `Rows ${layout.left.join(', ')} are past the script but have takes, so they stay: ask the user before removing them.` : '',
            layout.planned.length ? '' : 'Tell the user the story in a few lines (the logline and each row\'s beat) and render only when they ask (or Auto is on).',
          ].filter(Boolean).join(' '),
        },
      }
    },
  })
}
