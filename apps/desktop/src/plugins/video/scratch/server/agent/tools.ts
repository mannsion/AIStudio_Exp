import * as v from 'valibot'
import { H3_SECTIONS, joinSections, promptSections, SECTION_HEAD, syncedPrompt, type H3Section } from '../../domain/h3test-sync'
import { rowDraft, testRenderParts } from '../../domain/rows'
import type { JsonValue } from '~/lib/json'
import { processSingleton } from '~/server/process-singleton'
import { activeOutput } from '../../domain/rows'
import { H3_SECONDS, h3Frames } from '~/lib/video/h3'
import { askedSize } from '~/lib/video/asked'
import { limitsWhy } from '~/lib/video/h3-limits'
import { h3SpokenLine } from '~/lib/video/h3-prompt'
import { videoLimits } from '~/server/video/limits'
import type { H3Speaker, H3Words } from '~/lib/video/types'
import { defineTool, errorText, once, useConfiguredTool, type AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { H3RecipeId, ScratchChange, ScratchRow, ScratchSession, ScratchView } from '../../contracts/types'
import { runShots, type H3Run } from '../../domain/h3run'
import { rowsWords } from '../../domain/script'
import { replanRunFrom, setRunOn } from '../h3run'
import { TOOLSETS, WRITER } from '../../contracts/targets'
import { adultAllowed, clip, lengthWords, matchName, mediaNamed, norm, problemsOfRow, rowNumbered, scratchSummary, scratchService, secondsText, speechOf, startsFrom, takesAtAnotherLength, Teach, voiceWord, warningsOfRow } from './handles'
import { adultRuleCast, bareWordsProblem } from '../../domain/wardrobe'

/**
 * Bit's tools on a Scratch page (agent doc toolsets/video-scratch). Design law, as Film's: flat scalar parameters, rows by
 * number from 1, takes by number, pictures by `#N`, every mistake answered with `{ ok: false, error, fix }` naming the corrected
 * call, and nothing that blocks for minutes. The tools call the same `ScratchService` the page does, so what Bit can do is
 * what the user can do. Bit works the string and its words only: the models, LoRAs, mode and other H3 tuning are the user's.
 */

/** The kit every tool file uses: the service, the session, the Teach wrapper, applying changes, the schemas. */
/** `{{open}}Name{{close}}` in the agent docs: a reference picture's tag. */
export const BRACES = { open: '{{', close: '}}' }

/** Auto mode's requests open with these words (client/string/auto.tsx `autoRequest`): only then may Bit render. */
export const AUTO_REQUEST = 'Auto mode is on (the switch under the timeline)'
/** What Bit may do in Auto mode: carry the string on (read it, place references, set a row's carry, lay out the script, add and write a row with its words and sound) and render it. */
const AUTO_TOOLS = new Set(['read_scratch', 'add_row', 'write_row', 'cut_to', 'uncut', 'set_speaker', 'say', 'unsay', 'render_row', 'wait', 'place', 'unplace', 'move_guide', 'set_row', 'apply_script', 'start_auto', 'make_picture', 'use_picture'])
/** What Bit may do in an H3Test session (a session of `kind: 'test'`): write the selected shot's words, and read. */
/**
 * H3Test: Bit writes the MiniMax H3 prompt (the prompt box) and reads the session, nothing else — he never renders here either.
 * `start_auto` is his way to say yes when the user asks him to keep the test going ("use auto mode and keep extending it"): the
 * page's Auto then asks him for each video's prompt and does the rendering and the continuing itself.
 */
const H3TEST_TOOLS = new Set(['read_scratch', 'write_prompt', 'write_section', 'set_line', 'remove_line', 'new_video', 'open_video', 'start_auto', 'stop_auto', 'run_status', 'use_reference', 'redo_from'])
/** Tools that render a take: Auto mode only. A scene's opening picture (`make_picture`) is drawn in and out of Auto, so a scene is ready before it renders. */
const RENDER_TOOLS = new Set(['render_row'])

/**
 * Why Bit may not run a tool now, or null. Outside Auto mode he never renders (the user renders), but he may ask for Auto
 * (`start_auto`: not a render tool); in Auto mode he only carries the string on: the row above's last frames, sound and
 * references go forward by themselves, he may place references, set a row's carry and lay out the script, writes the next
 * row's words and sound and renders it.
 */
export function scratchGate(name: string, request: string): string | null {
  const auto = request.trimStart().startsWith(AUTO_REQUEST)
  if (auto) return AUTO_TOOLS.has(name) ? null : `In Auto mode Bit only carries the string on (read it, place references, add and write the next row, render it): ${name} is not part of that.`
  if (RENDER_TOOLS.has(name)) return 'Bit renders only in Auto. When the user asked for the video (render it, auto render it, go on by yourself), lay the rows out, call start_auto() last and end your turn: the page switches Auto on and asks you for each row. Otherwise write the row and say it is ready (the user renders it).'
  return null
}

/** Why Bit may not run a tool in an H3Test session (the session's kind is 'test'), or null. */
export function h3testGate(name: string, test: boolean): string | null {
  return test && !H3TEST_TOOLS.has(name) ? `In H3Test Bit writes the MiniMax H3 prompt only (write_prompt); ${name} is not part of that. The user picks a recipe and presses Render.` : null
}

export function helpers(context: ToolsetContext, toolset: string) {
  const sessionId = context.subject.id
  const service = () => scratchService(context.services)
  const policy = () => context.policies.video.scratch
  const describe = (name: string) => context.docs.render(`toolsets/${toolset}`, `Tool: ${name}`, BRACES)
  /** Registers a tool: idempotent per call, and a Teach (a mistake with its fix) becomes the result `{ ok: false, error, fix }`. */
  const tool = <T extends v.GenericSchema>(definition: Omit<Parameters<typeof defineTool<T>>[0], 'description'>) => useConfiguredTool(context, toolset, defineTool<T>({
    ...definition, description: describe(definition.name),
    run: (call) => once(context, call.toolCallId, async (): Promise<AgentToolResult> => {
      const refused = scratchGate(definition.name, context.request) ?? h3testGate(definition.name, (await service().view(sessionId))?.session.kind === 'test')
      if (refused) return { output: { ok: false, error: refused } }
      try { return await definition.run(call) } catch (error) {
        if (error instanceof Teach) return { output: { ok: false, error: error.message, fix: error.fix } }
        throw error
      }
    }),
  }))
  const record = (kind: string, label: string, detail: string | null, status: 'done' | 'failed' = 'done') => context.record({ kind, label, status, detail, imageId: null, targetId: sessionId })
  const load = async (): Promise<ScratchView> => {
    const view = await service().view(sessionId)
    if (!view) throw new Error('This session no longer exists.')
    return view
  }
  /**
   * Reads the session, builds changes from it and applies them, one revision after the other; a stale revision (the user edited
   * meanwhile) reads again, and a change the domain refuses becomes a Teach with the domain's sentence.
   */
  const change = async (build: (view: ScratchView) => ScratchChange | ScratchChange[]): Promise<ScratchView> => {
    for (let attempt = 0; ; attempt++) {
      const view = await load()
      const changes = [build(view)].flat()
      try {
        let session = view.session
        for (const next of changes) session = await service().change(sessionId, next, session.revision)
        return { ...view, session }
      } catch (error) {
        if (error instanceof Error && error.name === 'ScratchConflictError' && attempt < 2) continue
        throw new Teach(errorText(error), 'read_scratch()')
      }
    }
  }
  /** Changes one row (named by its number from the session as it is now); returns the session after, the row and its number. */
  const editRow = async (ref: string | number, build: (row: ScratchRow, number: number, view: ScratchView) => Partial<Omit<ScratchRow, 'id'>>, example = 'read_scratch()') => {
    let number = 0
    const view = await change((now) => {
      const found = rowNumbered(now.session.rows, ref, example)
      number = found.number
      return { kind: 'row', rowId: found.row.id, row: build(found.row, found.number, now) }
    })
    return { view, number, row: view.session.rows[number - 1]! }
  }
  /** Changes one row's words. */
  const editWords = (ref: string | number, build: (words: H3Words, row: ScratchRow, number: number, view: ScratchView) => Partial<H3Words>, example?: string) =>
    editRow(ref, (row, number, view) => ({ words: { ...row.words, ...build(row.words, row, number, view) } }), example)
  // the longest row the video engine's card runs well, read once the tools are registered (a row's length warnings stay within it)
  let cardFrames: number | undefined
  void videoLimits().then((card) => { cardFrames = card.maxFrames }).catch(() => {})
  /** Where a row stands after a change: the first problems that keep it from rendering, and what may make it come out worse. */
  const standing = (view: ScratchView, row: ScratchRow) => {
    const problems = problemsOfRow(view.session, row, view.takes)
    const warnings = warningsOfRow(view.session, row, view.takes, cardFrames)
    return {
      ...problems.length ? { problems: problems.slice(0, 3), ...problems.length > 3 ? { more_problems: problems.length - 3 } : {} } : {},
      ...warnings.length ? { warnings } : {},
    }
  }
  const limits = context.policies.validation
  const schema = {
    text: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars))),
    reqText: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars)),
    name: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))),
    reqName: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars)),
    /** A row, a take or a bin picture: "2", "#2", a label, or the number itself. */
    ref: v.union([v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars)), v.number()]),
    count: (min: number, max: number) => v.pipe(v.number(), v.integer(), v.minValue(min), v.maxValue(max)),
    flag: v.optional(v.boolean()),
  }
  return { sessionId, service, policy, describe, tool, record, load, change, editRow, editWords, standing, schema, limits }
}

/** "S1", "s1", "1" and "speaker 2" as `S1`, `S2`; null for anything else (a name). */
function idOf(text: string): string | null {
  const match = text.trim().match(/^(?:s|speaker)?\s*(\d{1,2})$/i)
  return match ? `S${Number(match[1])}` : null
}

const SET_SPEAKER = 'set_speaker(name="June", voice="a woman in her thirties with a low warm voice, unhurried, a soft London accent")'

/** "S1", "s1", "1" and "speaker 2" as `S1`, `S2`. */
export function speakerId(text: string): string {
  const id = idOf(text)
  if (!id) throw new Teach(`"${text}" is not a speaker id: speakers are S1, S2, S3…`, SET_SPEAKER)
  return id
}

/** The cast voice a call names: its id ("S1") or its name ("June", forgiving), or why not. */
export function castVoice(cast: readonly H3Speaker[], text: string, example: string): H3Speaker {
  const id = idOf(text)
  const found = id ? cast.find((speaker) => speaker.id === id) : matchName(cast, text, (speaker) => [speaker.name ?? '']).item
  if (found) return found
  const known = cast.length ? `The cast: ${cast.map((speaker) => voiceWord(speaker, 50)).join('; ')}.` : 'The string has no voices yet.'
  throw new Teach(`No voice in the cast is "${text}". ${known} Give the speaker a voice first.`, example)
}

/** The next free voice id: S1, S2… */
const nextVoiceId = (cast: readonly H3Speaker[]) => {
  let n = cast.length + 1
  while (cast.some((speaker) => speaker.id === `S${n}`)) n++
  return `S${n}`
}

// ---- the string: rows and their words ------------------------------------------------------------

export function registerScratch(context: ToolsetContext) {
  const { sessionId, service, policy, tool, record, load, change, editRow, editWords, standing, schema, limits } = helpers(context, TOOLSETS.scratch)
  const secondsOf = v.optional(v.pipe(v.number(), v.minValue(1), v.maxValue(60)))
  /**
   * A row's own length as a call gives it: 4 s up to the longest the video engine's card runs well (anything within half a second
   * of that range lands on H3's grid); only a length H3 cannot run at all is refused, with the call that fits.
   */
  const rowSeconds = async (seconds: number, example: (fit: number) => string): Promise<number> => {
    const card = await videoLimits()
    const top = Math.min(H3_SECONDS.max, card.maxSeconds)
    if (!Number.isFinite(seconds) || seconds < H3_SECONDS.min - 0.5 || seconds > top + 0.5) {
      throw new Teach(`A row runs ${H3_SECONDS.min} to ${Math.round(top * 10) / 10} seconds here (${h3Frames(top, card.maxFrames)} frames on H3's grid). ${limitsWhy(card)} A beat that needs more is two rows.`, example(Math.min(top, Math.max(H3_SECONDS.min, Math.round(Number(seconds) || H3_SECONDS.default)))))
    }
    return Math.min(top, Math.max(H3_SECONDS.min, seconds))
  }
  const longWords = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars))

  tool({
    name: 'read_scratch', input: v.strictObject({ row: v.optional(schema.ref) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      if (view.session.kind === 'test') {
        // H3Test: every video's prompt, the open one marked; nothing of rows reaches Bit
        const open = openVideo(view.session)?.id
        const videos = view.session.rows.map((row, index): Record<string, JsonValue> => {
          const prompt = row.words.raw?.trim() || null
          if (row.id !== open || !prompt) return { video: index + 1, prompt }
          // the video Bit works on: its sentences and lines numbered, as set_line and remove_line take them
          const detail = promptSections(prompt).get('detailed_description') ?? ''
          return {
            video: index + 1, open: true, prompt,
            sentences: sentencesOf(detail).map((sentence, at) => `${at + 1}. ${sentence}`),
            lines: writtenLines(detail).map((line, at) => `${at + 1}. ${line.id}${line.voiced ? ` (${line.voice})` : ''}: ${line.words}`),
          }
        })
        const rendering = view.takes.filter((take) => take.state === 'queued' || take.state === 'running').length
        return { output: { ok: true, videos, ...rendering ? { rendering } : {}, brief: `${videos.length} video${videos.length === 1 ? '' : 's'}; write_prompt(video=N) replaces one's prompt, the open one by default.` } }
      }
      const only = data.row === undefined ? undefined : rowNumbered(view.session.rows, data.row).number
      return { output: scratchSummary(view, service().jobs(view.session.id), only, (await videoLimits()).maxFrames) }
    },
  })

  /** Effects (H3's style embeddings) named in plain words, matched forgivingly against the shipped list ("none" clears them). */
  const effectsNamed = async (text: string, example: string): Promise<string[]> => {
    const names = text.split(/[,;\n]+/).map((name) => name.trim()).filter((name) => name && !/^(none|off)$/i.test(name))
    const { embeddings: installed } = await service().videoOptions()
    return names.map((name) => {
      const { item, many } = matchName(installed, name, (entry) => [entry, entry.replace(/^minimaxh3_/, ''), entry.replace(/^minimaxh3_/, '').replaceAll('_', ' ')])
      if (!item) throw new Teach(many.length ? `"${name}" matches several effects: ${many.join(', ')}.` : `No effect matches "${name}". Known: ${installed.map((entry) => entry.replace(/^minimaxh3_/, '').replaceAll('_', ' ')).join(', ') || 'none'}.`, example)
      return item
    })
  }

  /**
   * Words Bit writes into a row himself are held to the adult rule (domain/wardrobe.ts `bareWordsProblem`): words that leave
   * someone bare, or take off what covers them, need the script's cast to state that person is 18 or over and the workspace to
   * allow adult content; with no script they go through the script writer. An H3Test has no script and is not read here.
   */
  const heldToAdultRule = async (texts: readonly (string | null | undefined)[]) => {
    const words = texts.filter((text): text is string => typeof text === 'string' && text.trim().length > 0)
    if (!words.length) return
    const view = await load()
    if (view.session.kind === 'test') return
    const problem = bareWordsProblem(words, adultRuleCast(view.session.script?.cast ?? null, view.session.cast), await adultAllowed())
    if (problem) throw new Teach(problem, `${WRITER.start}(task="...", wait=true)`)
  }

  tool({
    name: 'add_row',
    input: v.strictObject({
      after: v.optional(schema.ref), seconds: secondsOf, carry_audio: schema.flag, style: schema.text, shot: schema.text, soundscape: schema.text, music: schema.text,
      embeddings: schema.text, beat: schema.text, ends: schema.text,
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      await heldToAdultRule([data.shot, data.beat, data.ends])
      const before = await load()
      // a new row starts at the string's length for new rows; `seconds` gives it the length its beat needs
      const seconds = data.seconds === undefined ? undefined : await rowSeconds(data.seconds, (fit) => `add_row(seconds=${fit}, shot="...")`)
      const after = data.after === undefined || /^(end|last|bottom)$/i.test(String(data.after).trim()) ? null : rowNumbered(before.session.rows, data.after, 'add_row(after=1, shot="...")').row
      const effects = data.embeddings === undefined ? undefined : await effectsNamed(data.embeddings, 'add_row(shot="...", embeddings="bullet time")')
      const words: Partial<H3Words> = {
        ...data.style !== undefined ? { style: data.style } : {}, ...data.soundscape !== undefined ? { soundscape: data.soundscape } : {}, ...data.music !== undefined ? { music: data.music } : {},
        ...data.shot ? { shots: [{ id: crypto.randomUUID(), at: 0, text: data.shot }] } : {}, ...effects ? { embeddings: effects } : {},
      }
      const known = new Set(before.session.rows.map((row) => row.id))
      const added = await change(() => ({ kind: 'addRow', ...after ? { after: after.id } : {}, words }))
      const fresh = added.session.rows.find((row) => !known.has(row.id))
      if (!fresh) throw new Teach('The row was not added.', 'read_scratch()')
      const number = added.session.rows.indexOf(fresh) + 1
      let view = added
      if (data.carry_audio !== undefined) {
        if (number === 1) throw new Teach('Row 1 has no row above to carry sound from. The row was added.', 'set_row(row=1, seed=7)')
        view = (await editRow(number, () => ({ carryAudio: data.carry_audio }))).view
      }
      if (data.beat !== undefined || data.ends !== undefined || seconds !== undefined) {
        view = (await editRow(number, () => ({ ...data.beat !== undefined ? { beat: data.beat } : {}, ...data.ends !== undefined ? { ends: data.ends } : {}, ...seconds !== undefined ? { seconds } : {} }))).view
      }
      const row = view.session.rows[number - 1]!
      const from = startsFrom(view.session, row, view.takes)
      record('row', `Added row ${number}`, data.beat ? clip(data.beat, 90) : data.shot ? clip(data.shot, 90) : null)
      return {
        output: {
          ok: true, row: number, rows: view.session.rows.length, length: lengthWords(row.seconds), ...from ? { starts_from: from } : {}, ...standing(view, row),
          note: number === 1
            ? 'Row 1 opens the string: draw its opening picture (make_picture) or use one from the bin (use_picture) before its first render, unless the session opens scenes on words.'
            : `Row ${number} opens on row ${number - 1}'s last frames${from ? ` (${clip(from, 160)})` : ''}: one short sentence of where everyone is, then its own new beat. Nothing rows 1 to ${number - 1} showed happens again.${row.beat.trim() ? '' : ' Give it its beat and ends (write_row).'}`,
        },
      }
    },
  })

  /** H3Test: the video a call names (its number), else the one Bit's turn works on. */
  const videoOf = (view: ScratchView, number: number | undefined, example: string): ScratchRow => {
    if (number === undefined && pinnedGone(view.session)) throw new Teach('The video you were working on was deleted while you worked: nothing was written. Ask the user which video to write, or name it (video=N).', example)
    const row = number === undefined ? openVideo(view.session) : view.session.rows[number - 1]
    if (!row) throw new Teach(`There is no video ${number}: the test has ${view.session.rows.length}.`, example)
    return row
  }
  /** The video's prompt in sections, for the tools that change a part: refused when text sits outside the sections (it would be lost). */
  const sectionsToEdit = (row: ScratchRow, example: string): Map<H3Section, string> => {
    const prompt = row.words.raw ?? ''
    const first = /^(?:subject_definitions|summary|retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):/m.exec(prompt)
    const loose = (first ? prompt.slice(0, first.index) : prompt).trim()
    if (loose) throw new Teach(`This prompt has text outside H3's sections ("${loose.slice(0, 80)}…"), which a part-edit would lose: rewrite it whole with write_prompt, in the six sections.`, example)
    const heads = [...prompt.matchAll(SECTION_HEAD)].map((match) => match[1])
    const twice = heads.find((name, index) => heads.indexOf(name) !== index)
    if (twice) throw new Teach(`This prompt has ${twice} twice, and a part-edit keeps only one: rewrite it whole with write_prompt, each section once.`, example)
    return promptSections(prompt)
  }
  /**
   * H3Test: puts a prompt in a video's box as written. Nothing judges it: Bit writes it right from his instructions (MiniMax H3's
   * rules are in his system prompt). Only the input lines follow the video's real inputs (definitions, retention, the summary's
   * task, a follower's look), whatever was written.
   */
  const savePrompt = async (row: ScratchRow, written: string, label: string): Promise<AgentToolResult> => {
    const view = await load()
    const index = view.session.rows.findIndex((one) => one.id === row.id)
    const first = view.session.rows[0]!
    const lead = index > 0 && row.linked !== false && first.words.raw?.trim() ? { prompt: first.words.raw, pictures: first.media.pictures.map((picture) => picture.key) } : null
    const prompt = syncedPrompt(written, testRenderParts(rowDraft(view.session, row, []).parts, view.media, written), view.media, lead)
    await change(() => ({ kind: 'row', rowId: row.id, row: { words: { ...row.words, raw: prompt } } }))
    promptWritten.add(context.messageId)
    record('words', label, `${prompt.trim().split(/\s+/).filter(Boolean).length} words`)
    return { output: { ok: true, prompt, brief: 'The prompt box holds exactly this now; tell the user in one sentence what changed.' } }
  }

  tool({
    name: 'write_prompt', input: v.strictObject({ video: v.optional(schema.count(1, 200)), prompt: v.pipe(v.string(), v.maxLength(limits.longTextChars * 4)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // H3Test: a whole new prompt for a video's box, sent to MiniMax H3 word for word
      const example = 'write_prompt(prompt="subject_definitions:\\n<Subject 1> is June in <Picture 1>.\\n\\nsummary:\\n...")'
      return await savePrompt(videoOf(await load(), data.video, example), data.prompt.trim(), 'Wrote the prompt')
    },
  })

  tool({
    name: 'write_section', input: v.strictObject({ video: v.optional(schema.count(1, 200)), section: v.picklist(H3_SECTIONS), text: v.pipe(v.string(), v.maxLength(limits.longTextChars * 2)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // one section rewritten, the others kept as they are (an empty prompt starts with this section)
      const example = 'write_section(section="overall_soundscape", text="Rain on the glass, quiet room tone.")'
      const row = videoOf(await load(), data.video, example)
      const text = data.text.trim()
      if (!text) throw new Teach('A section needs its text (N/A for no music).', example)
      const sections = sectionsToEdit(row, example)
      sections.set(data.section, text)
      return await savePrompt(row, joinSections(sections), `Wrote ${data.section}`)
    },
  })

  tool({
    name: 'set_line',
    input: v.strictObject({
      video: v.optional(schema.count(1, 200)), line: v.optional(schema.count(1, 40)), after: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(400))),
      who: v.pipe(v.string(), v.maxLength(60)), speaker: v.pipe(v.string(), v.regex(/^S\d{1,2}$/)), voice: v.optional(v.pipe(v.string(), v.maxLength(120))),
      action: v.optional(v.pipe(v.string(), v.maxLength(200))), words: v.pipe(v.string(), v.minLength(1), v.maxLength(200)), language: v.optional(v.pipe(v.string(), v.maxLength(30))),
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // one spoken line written the one way MiniMax reads it (the line writer Scratch and Scripts share), in place of line N or after sentence N
      const example = 'set_line(after=3, who="<Subject 1>", speaker="S1", voice="a soft low female voice", words="You came back.")'
      const row = videoOf(await load(), data.video, example)
      const sections = sectionsToEdit(row, example)
      if (!sections.has('detailed_description')) throw new Teach('The prompt has no detailed_description yet: write the shot first (write_section or write_prompt), then its lines.', 'write_section(section="detailed_description", text="Warm light. [Shot 1] ...")')
      const detail = sections.get('detailed_description')!
      const lines = writtenLines(detail)
      const replaced = data.line === undefined ? null : lines[data.line - 1]
      if (data.line !== undefined && !replaced) throw new Teach(`There is no line ${data.line}: this video has ${lines.length}. read_scratch numbers them.`, 'set_line(line=1, who="<Subject 1>", speaker="S1", words="...")')
      const ends = sentenceEnds(detail)
      if (!replaced && data.after === undefined) throw new Teach('Say where the line goes: after=N puts it after sentence N of detailed_description (read_scratch numbers them), line=N replaces line N.', example)
      if (!replaced && data.after! > ends.length) throw new Teach(`detailed_description has ${ends.length} sentences: after is 0 to ${ends.length}.`, example)
      const at = replaced ? replaced.start : data.after === 0 ? 0 : ends[data.after! - 1]!
      // the words as a person says them, and the voice on the speaker's first line only (MiniMax's form)
      const said = asSaid(data.words.trim().replace(/^["“”']+|["“”']+$/g, ''))
      const action = (data.action ?? '').trim()
      const earlier = lines.some((line) => line !== replaced && line.id === data.speaker && line.start < at)
      const voice = earlier ? '' : (data.voice ?? '').trim() || (replaced?.voiced ? replaced.voice : '')
      const line = h3SpokenLine({ who: data.who.trim(), id: data.speaker, voice, action, words: said, language: (data.language ?? 'English').trim() || 'English', voiceover: false })
      const next = replaced ? `${detail.slice(0, replaced.start)}${line}${detail.slice(replaced.end)}` : at === 0 ? `${line} ${detail}` : `${detail.slice(0, at)} ${line}${detail.slice(at)}`
      sections.set('detailed_description', next.replace(/[ \t]{2,}/g, ' '))
      return await savePrompt(row, joinSections(sections), replaced ? `Rewrote line ${data.line}` : 'Added a line')
    },
  })

  tool({
    name: 'remove_line', input: v.strictObject({ video: v.optional(schema.count(1, 200)), line: schema.count(1, 40) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'remove_line(line=2)'
      const row = videoOf(await load(), data.video, example)
      const sections = sectionsToEdit(row, example)
      const detail = sections.get('detailed_description') ?? ''
      const line = writtenLines(detail)[data.line - 1]
      if (!line) throw new Teach(`There is no line ${data.line}: read_scratch numbers them.`, example)
      sections.set('detailed_description', `${detail.slice(0, line.start)}${detail.slice(line.end)}`.replace(/[ \t]{2,}/g, ' ').replace(/ +([.,])/g, '$1').trim())
      return await savePrompt(row, joinSections(sections), `Removed line ${data.line}`)
    },
  })

  tool({
    name: 'new_video', input: v.strictObject({ from: v.optional(schema.count(1, 200)), prompt: v.optional(v.pipe(v.string(), v.maxLength(limits.longTextChars * 4))) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // H3Test: a new video after another, continuing it: its references and inputs, its newest finished take's last frame as the start
      const view = await load()
      const source = data.from === undefined ? openVideo(view.session) : view.session.rows[data.from - 1]
      if (!source) throw new Teach(`There is no video ${data.from}: the test has ${view.session.rows.length}.`, 'new_video(from=1)')
      const number = view.session.rows.indexOf(source) + 1
      const made = await service().continueVideo(sessionId, source.id)
      turnVideos.set(sessionId, { messageId: context.messageId, rowId: made.rowId })
      // its own prompt, saved like every write (the video stands either way, with the copied prompt)
      const written = data.prompt === undefined ? null
        : await savePrompt((await load()).session.rows.find((row) => row.id === made.rowId)!, data.prompt.trim(), 'Wrote the new video\'s prompt').then(() => null, (error: unknown) => error instanceof Teach ? error.message : errorText(error))
      const at = (await load()).session.rows.findIndex((row) => row.id === made.rowId) + 1
      const take = made.frameFrom
      const look = Boolean(made.lookFrom)
      const lookNumber = made.lookFrom && made.lookFrom === made.frameFrom ? number : 1
      record('row', `Video ${at} continues video ${number}`, take ? 'starts on its active output\'s last frame' : 'no output yet: the same start picture')
      return { output: { ok: true, video: at, active: true, ...written ? { prompt_not_written: written } : {}, starts: take ? `the last frame of video ${number}'s active output` : `video ${number}'s start picture (it has no output yet)`, ...look ? { look: `video ${lookNumber}'s active output, as a Look reference video` } : {}, brief: `Video ${at} is open; write its prompt with write_prompt.` } }
    },
  })

  tool({
    name: 'open_video', input: v.strictObject({ video: schema.count(1, 200) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      await change((now) => {
        const row = now.session.rows[data.video - 1]
        if (!row) throw new Teach(`There is no video ${data.video}: the test has ${now.session.rows.length}.`, 'open_video(video=1)')
        turnVideos.set(sessionId, { messageId: context.messageId, rowId: row.id })
        promptWritten.add(context.messageId)
        return { kind: 'active', rowId: row.id }
      })
      return { output: { ok: true, video: data.video, active: true } }
    },
  })

  /** H3Test's run, as Bit reads it: on or paused (and why), the plan, what each video still owes and what is under way. */
  const runReport = (run: H3Run | null, rows: readonly ScratchRow[]): Record<string, JsonValue> => {
    if (!run) return { auto: 'off', plan: 'none yet' }
    const numberOf = (rowId: string) => rows.findIndex((row) => row.id === rowId) + 1
    const owed = rows.flatMap((row, index) => {
      const debt = run.owed[row.id]
      return debt ? [`video ${index + 1}: ${[debt.words ? 'words' : '', debt.take ? 'render' : ''].filter(Boolean).join(' and ')}`] : []
    })
    const step = run.step
    return {
      auto: run.on ? 'on' : run.finishedAt ? 'finished' : 'off', mode: run.mode === 'fresh' ? 'original videos' : 'continuing', ...run.error ? { paused: run.error } : {},
      goal: run.goal || 'none given', videos: run.shots ? `${rows.length} of ${run.shots}` : `${rows.length} (until switched off)`, recipe: run.recipe,
      ...run.beats.length ? { beats: run.beats.map((beat, index) => `${index + 1}. ${beat}`) } : {},
      ...run.feedback ? { steering: run.feedback } : {},
      owed: owed.length ? owed : 'nothing: every video is rendered',
      ...step ? { now: step.kind === 'video' ? `continuing video ${numberOf(step.fromRowId)} into a new video` : `${step.kind === 'words' ? 'writing' : 'rendering'} video ${numberOf(step.rowId)}` } : {},
    }
  }
  /** The recipe Auto renders with when it has none yet: the newest output's, else Turbo. */
  const recipeNow = (view: ScratchView): H3RecipeId => view.run?.recipe ?? view.takes.find((take) => take.lane)?.lane ?? 'turbo'

  tool({
    name: 'redo_from',
    input: v.strictObject({
      video: schema.count(1, 200), to: v.optional(schema.count(1, 200)), feedback: v.optional(v.pipe(v.string(), v.maxLength(limits.longTextChars))),
      rewrite: schema.flag, beats: v.optional(v.array(v.pipe(v.string(), v.maxLength(limits.longTextChars)))),
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // H3Test: that video and the ones after it planned again and rendered again, in order, each from the one above it as it then stands
      const view = await load()
      if (!view.session.rows[data.video - 1]) throw new Teach(`There is no video ${data.video}: the test has ${view.session.rows.length}.`, 'redo_from(video=1)')
      const feedback = (data.feedback ?? '').trim()
      const run = await replanRunFrom(sessionId, { from: data.video - 1, ...data.to ? { to: data.to - 1 } : {}, feedback, ...data.rewrite !== undefined ? { rewrite: data.rewrite } : {}, ...data.beats ? { beats: data.beats } : {}, recipe: recipeNow(view) })
      const last = Math.min(data.to ?? view.session.rows.length, view.session.rows.length)
      record('row', `Replanned from video ${data.video}`, last > data.video ? `videos ${data.video} to ${last}, in order` : `video ${data.video}`)
      return {
        output: {
          ok: true, ...runReport(run, view.session.rows),
          brief: `Auto renders video ${data.video}${last > data.video ? ` to ${last}` : ''} again, one at a time, each from the one above it${feedback || data.rewrite ? ', asking you to write each prompt again first' : ' with its words as they are'}. Finished videos above it stay. Say in one short sentence what you are putting right and end your turn.`,
        },
      }
    },
  })

  tool({
    name: 'stop_auto', input: v.strictObject({}),
    run: async (): Promise<AgentToolResult> => {
      const view = await load()
      if (view.session.kind !== 'test') throw new Teach('stop_auto is H3Test\'s: the user switches a Scratch string\'s Auto off.', 'read_scratch()')
      const run = await setRunOn(sessionId, false)
      record('row', 'Auto off', null)
      return { output: { ok: true, ...runReport(run, view.session.rows), brief: 'Auto is off; a render under way finishes. Say so in one sentence.' } }
    },
  })

  tool({
    name: 'run_status', input: v.strictObject({}),
    run: async (): Promise<AgentToolResult> => {
      const view = await load()
      return { output: { ok: true, ...runReport(view.run ?? null, view.session.rows) } }
    },
  })

  tool({
    name: 'use_reference', input: v.strictObject({ video: schema.count(1, 200), item: schema.ref, replace: schema.flag, name: schema.name }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // H3Test: a bin picture as a reference picture of a video (the ones after it that follow take it too); `replace` clears its others first
      const example = `use_reference(video=${data.video}, item="#3")`
      const view = await load()
      const row = view.session.rows[data.video - 1]
      if (!row) throw new Teach(`There is no video ${data.video}: the test has ${view.session.rows.length}.`, example)
      const entry = mediaNamed(view.media, data.item, { kinds: ['picture'], ready: true, example })
      try {
        if (data.replace) await service().unplaceInRow(sessionId, row.id, { role: 'picture' })
        await service().placeInRow(sessionId, row.id, { media: entry.item.id, role: 'picture', options: data.name ? { name: data.name } : {} })
      } catch (error) {
        throw new Teach(errorText(error), `read_scratch(video=${data.video}) shows its references; then use_reference(...) again`)
      }
      record('media', `Reference on video ${data.video}`, entry.item.label)
      return { output: { ok: true, video: data.video, reference: entry.item.label, brief: `Video ${data.video} holds it now. To carry it into the renders call redo_from(video=${data.video}, feedback="…") with what it is for.` } }
    },
  })

  tool({
    name: 'write_row',
    input: v.strictObject({
      row: schema.ref, style: schema.text, shot: schema.text, shot_number: v.optional(schema.count(1, 20)), soundscape: schema.text, music: schema.text, summary: schema.text,
      embeddings: schema.text, raw: v.optional(v.pipe(v.string(), v.maxLength(limits.longTextChars * 4))), beat: schema.text, ends: schema.text, seconds: secondsOf,
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      await heldToAdultRule([data.shot, data.raw, data.beat, data.ends, data.summary])
      const { row: _row, shot_number: _shot, beat, ends, seconds: wanted, ...fields } = data
      if (Object.values(fields).every((value) => value === undefined) && beat === undefined && ends === undefined && wanted === undefined) throw new Teach('Nothing to write: give at least one field.', 'write_row(row=1, shot="...")')
      // the row's own length: as long as what happens in it
      const seconds = wanted === undefined ? undefined : await rowSeconds(wanted, (fit) => `write_row(row=${typeof data.row === 'number' ? data.row : 1}, seconds=${fit})`)
      // the story's spine (and the length) first, so the words below are checked against it
      const spine = beat !== undefined || ends !== undefined || seconds !== undefined
        ? await editRow(data.row, () => ({ ...beat !== undefined ? { beat } : {}, ...ends !== undefined ? { ends } : {}, ...seconds !== undefined ? { seconds } : {} }), 'write_row(row=1, beat="...")')
        : null
      if (spine && Object.values(fields).every((value) => value === undefined)) {
        const { view, number, row } = spine
        const wroteSpine = [beat !== undefined ? 'beat' : '', ends !== undefined ? 'ends' : '', seconds !== undefined ? `seconds (${lengthWords(row.seconds)})` : ''].filter(Boolean)
        record('words', `Wrote row ${number}'s ${wroteSpine.join(' and ')}`, clip(row.beat || row.ends, 90))
        return { output: { ok: true, row: number, wrote: wroteSpine, ...standing(view, row) } }
      }
      if (data.shot_number !== undefined && data.shot === undefined) throw new Teach('shot_number only goes with shot (the text of that shot).', `write_row(row=1, shot_number=${data.shot_number}, shot="...")`)
      const embeddings = data.embeddings === undefined ? undefined : await effectsNamed(data.embeddings, 'write_row(row=1, embeddings="none")')
      const wrote: string[] = []
      const { view, number, row } = await editWords(data.row, (words) => {
        const patch: Partial<H3Words> = {}
        if (data.style !== undefined) { patch.style = data.style; wrote.push('style') }
        if (data.soundscape !== undefined) { patch.soundscape = data.soundscape; wrote.push('soundscape') }
        if (data.music !== undefined) { patch.music = data.music; wrote.push('music') }
        if (data.summary !== undefined) { patch.summary = data.summary; wrote.push('summary') }
        if (embeddings !== undefined) { patch.embeddings = embeddings; wrote.push('embeddings') }
        if (data.raw !== undefined) { patch.raw = data.raw.trim() ? data.raw : null; wrote.push(data.raw.trim() ? 'the prompt itself' : 'the fields back') }
        if (data.shot !== undefined) {
          const at = data.shot_number ?? 1
          if (at > words.shots.length) throw new Teach(`The row has ${words.shots.length === 1 ? 'one shot' : `shots 1 to ${words.shots.length}`}: cut_to(row=..., at=..., text="...") adds a later one.`, `cut_to(row=${typeof data.row === 'number' ? data.row : 1}, at=4, text="${clip(data.shot, 40)}")`)
          patch.shots = words.shots.map((shot, index) => index === at - 1 ? { ...shot, text: data.shot! } : shot)
          wrote.push(`shot ${at}`)
        }
        return patch
      }, 'write_row(row=1, shot="...")')
      if (seconds !== undefined) wrote.unshift(`seconds (${lengthWords(row.seconds)})`)
      if (ends !== undefined) wrote.unshift('ends')
      if (beat !== undefined) wrote.unshift('beat')
      record('words', `Wrote row ${number}`, clip(wrote.join(', '), 90))
      const from = startsFrom(view.session, row, view.takes)
      return {
        output: {
          ok: true, row: number, wrote, ...from && data.shot !== undefined && (data.shot_number ?? 1) === 1 ? { starts_from: from } : {}, ...standing(view, row),
          ...row.words.raw !== null && data.raw === undefined ? { note: 'The prompt is a raw override, so the fields are not sent: write_row(row=..., raw="") gives them back.' } : {},
        },
      }
    },
  })

  tool({
    name: 'cut_to', input: v.strictObject({ row: schema.ref, at: v.number(), text: schema.reqText }),
    run: async ({ data }): Promise<AgentToolResult> => {
      await heldToAdultRule([data.text])
      let shot = 0
      const { view, number, row } = await editWords(data.row, (words, found) => {
        if (data.at <= 0 || data.at >= found.seconds) throw new Teach(`A cut falls inside the row: between 0 and ${found.seconds} s (shot 1 starts at 0).`, `cut_to(row=${typeof data.row === 'number' ? data.row : 1}, at=${Math.round(found.seconds / 2 * 10) / 10}, text="${clip(data.text, 40)}")`)
        if (words.shots.some((item, index) => index > 0 && Math.abs(item.at - data.at) < 0.5)) throw new Teach(`There is already a cut near ${data.at} s.`, 'read_scratch(row=1)')
        const id = crypto.randomUUID()
        const shots = [...words.shots, { id, at: data.at, text: data.text }].sort((a, b) => a.at - b.at)
        shot = shots.findIndex((item) => item.id === id) + 1
        // lines of the shots after the new one keep their shot: their numbers move up
        return { shots, lines: words.lines.map((line) => line.shot >= shot ? { ...line, shot: line.shot + 1 } : line) }
      }, 'cut_to(row=1, at=4, text="...")')
      record('words', `Cut in a shot in row ${number}`, `shot ${shot} at ${secondsText(data.at)}`)
      return { output: { ok: true, row: number, shot, shots: row.words.shots.map((item, index) => `${index + 1}${index ? ` at ${secondsText(item.at)}` : ''}`), ...standing(view, row), note: 'Later shots were renumbered, and their dialogue lines moved with them.' } }
    },
  })

  tool({
    name: 'uncut', input: v.strictObject({ row: schema.ref, shot: schema.count(2, 20) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { view, number, row } = await editWords(data.row, (words) => {
        if (data.shot > words.shots.length) throw new Teach(`The row has shots 1 to ${words.shots.length}.`, 'read_scratch(row=1)')
        // its dialogue moves to the shot before; the shots after it move up
        return {
          shots: words.shots.filter((_, index) => index !== data.shot - 1),
          lines: words.lines.map((line) => line.shot === data.shot ? { ...line, shot: data.shot - 1 } : line.shot > data.shot ? { ...line, shot: line.shot - 1 } : line),
        }
      }, 'uncut(row=1, shot=2)')
      record('words', `Removed a shot of row ${number}`, `shot ${data.shot}`)
      return { output: { ok: true, row: number, shots: row.words.shots.length, ...standing(view, row), note: `Shot ${data.shot}'s dialogue moved to shot ${data.shot - 1}; later shots were renumbered.` } }
    },
  })

  tool({
    name: 'set_speaker', input: v.strictObject({ id: schema.name, name: schema.name, voice: longWords, age: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(150)))) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      let id = ''
      const view = await change((now) => {
        const cast = now.session.cast
        const named = data.name ? cast.find((speaker) => speaker.name && norm(speaker.name) === norm(data.name!)) : undefined
        id = data.id ? speakerId(data.id) : named?.id ?? nextVoiceId(cast)
        const at = cast.findIndex((speaker) => speaker.id === id)
        // the name as it was cast stays when the call only spells it another way ("june" for "June")
        const was = cast[at]?.name ?? ''
        // the age stays as cast unless the call states one (null clears it)
        const age = data.age !== undefined ? data.age : cast[at]?.age ?? null
        const entry: H3Speaker = { id, name: data.name && !(was && norm(was) === norm(data.name)) ? data.name : was || data.name || '', voice: data.voice, ...age !== null ? { age } : {} }
        return { kind: 'cast', cast: at >= 0 ? cast.map((speaker, index) => index === at ? entry : speaker) : [...cast, entry] }
      })
      const speaker = view.session.cast.find((item) => item.id === id)!
      record('speaker', `Cast ${id}${speaker.name ? ` (${speaker.name})` : ''}${typeof speaker.age === 'number' ? `, ${speaker.age}` : ''}`, clip(data.voice, 80))
      return {
        output: {
          ok: true, id, cast: view.session.cast.map((item) => voiceWord(item, 70)),
          note: `Every row that gives ${speaker.name || id} a line says this voice. Call them "${speaker.name || 'by the same words'}" in the shots too.`,
        },
      }
    },
  })

  tool({
    name: 'say',
    input: v.strictObject({ row: schema.ref, speaker: schema.reqName, words: longWords, action: schema.text, language: schema.name, shot: v.optional(schema.count(1, 20)), voiceover: schema.flag }),
    run: async ({ data }): Promise<AgentToolResult> => {
      await heldToAdultRule([data.action])
      let line = 0
      let id = ''
      const { view, number, row } = await editWords(data.row, (words, _row, _number, now) => {
        id = castVoice(now.session.cast, data.speaker, SET_SPEAKER).id
        const shot = data.shot ?? 1
        if (shot > words.shots.length) throw new Teach(`The row has ${words.shots.length === 1 ? 'one shot' : `shots 1 to ${words.shots.length}`}.`, `cut_to(row=${typeof data.row === 'number' ? data.row : 1}, at=4, text="...")`)
        line = words.lines.length + 1
        return { lines: [...words.lines, { id: crypto.randomUUID(), speaker: id, language: data.language || 'English', words: data.words, shot, voiceover: data.voiceover === true, ...data.action ? { action: data.action } : {} }] }
      }, 'say(row=1, speaker="June", action="looks up from the till", words="We\'re closed.")')
      record('speaker', `${id} says a line in row ${number}`, clip(data.words, 80))
      return {
        output: {
          ok: true, row: number, line, speech: speechOf(view.session, row), ...standing(view, row),
          note: data.voiceover ? 'Voiceover: the lips stay closed.' : 'A line stays inside its row: it cannot cross into the next.',
        },
      }
    },
  })

  tool({
    name: 'unsay', input: v.strictObject({ row: schema.ref, line: schema.ref }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { number, row } = await editWords(data.row, (words) => {
        if (String(data.line).trim().toLowerCase() === 'all') return { lines: [] }
        const index = Number(String(data.line).replace(/^\s*(line\s*)?#?/i, ''))
        if (!Number.isInteger(index) || index < 1 || index > words.lines.length) throw new Teach(words.lines.length ? `There is no line ${String(data.line)}: the row has lines 1 to ${words.lines.length}.` : 'The row has no spoken lines.', words.lines.length ? 'unsay(row=1, line=1)' : 'say(row=1, speaker="S1", words="...")')
        return { lines: words.lines.filter((_, at) => at !== index - 1) }
      }, 'unsay(row=1, line=1)')
      record('speaker', `Removed a line from row ${number}`, String(data.line))
      return { output: { ok: true, row: number, lines: row.words.lines.length, note: 'Later lines were renumbered.' } }
    },
  })

  tool({
    name: 'set_row',
    input: v.strictObject({ row: schema.ref, seconds: secondsOf, seed: v.optional(v.pipe(v.number(), v.integer(), v.minValue(-1))), carry_audio: schema.flag, carry_references: v.optional(v.boolean()), new_scene: v.optional(v.boolean()) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // each row runs its own length: as long as what happens in it
      const seconds = data.seconds === undefined ? undefined : await rowSeconds(data.seconds, (fit) => `set_row(row=${typeof data.row === 'number' ? data.row : 1}, seconds=${fit})`)
      if (seconds === undefined && data.seed === undefined && data.carry_audio === undefined && data.carry_references === undefined && data.new_scene === undefined) throw new Teach('Nothing to change: give seconds, seed, carry_audio, carry_references or new_scene.', 'set_row(row=2, seconds=8)')
      const { view, number, row } = await editRow(data.row, (found, at) => {
        if (data.new_scene !== undefined && at === 1) throw new Teach('Row 1 always opens a scene: it needs no new_scene.', 'set_row(row=2, new_scene=true)')
        if (data.carry_audio !== undefined && (data.new_scene ?? found.fresh === true)) throw new Teach(`Row ${at} is a new scene: it continues nothing, so it carries no sound (its references still carry).`, `set_row(row=${at}, new_scene=false)`)
        if (data.carry_audio !== undefined && at === 1) throw new Teach('Row 1 has no row above to carry sound from.', 'set_row(row=1, seed=7)')
        if (data.carry_references !== undefined && at === 1) throw new Teach('Row 1 has no row above to carry references from.', 'set_row(row=1, seed=7)')
        return {
          ...data.seed !== undefined ? { seed: data.seed < 0 ? null : data.seed } : {}, ...data.carry_audio !== undefined ? { carryAudio: data.carry_audio } : {},
          ...data.carry_references !== undefined ? { carryRefs: data.carry_references } : {}, ...data.new_scene !== undefined ? { fresh: data.new_scene } : {},
          ...seconds !== undefined ? { seconds } : {},
        }
      }, 'set_row(row=1, seed=7)')
      record('row', `Set row ${number}`, `${lengthWords(row.seconds)}${row.seed === null ? '' : ` · seed ${row.seed}`}${row.fresh ? ' · new scene' : ''}`)
      const scene = number > 1 && row.fresh === true
      return {
        output: {
          ok: true, row: number, length: lengthWords(row.seconds), seed: row.seed, ...number > 1 ? { new_scene: scene, ...scene ? {} : { carry_sound: row.carryAudio }, carry_references: row.carryRefs } : {}, ...standing(view, row),
          note: data.new_scene === true
            ? `Row ${number} now opens a new scene: it continues nothing, joins row ${number - 1} with a cut and opens on its own picture (make_picture(row=${number}, prompt="...") or use_picture) or its words; its shot opens on the new place, not on where row ${number - 1} ends. Its takes from before are from the old opening: render_row(row=${number}) again.`
            : data.new_scene === false ? `Row ${number} continues row ${number - 1} again (its start picture is gone): render_row(row=${number}) again once row ${number - 1} has a take.`
            : seconds !== undefined ? `Row ${number} now runs ${lengthWords(row.seconds)} (its cuts moved in proportion); its takes from before keep their old length: render_row(row=${number}) for one at the new length.`
            : 'A different seed, sound or reference setting needs a new take: render_row.',
        },
      }
    },
  })

  tool({
    name: 'start_auto',
    input: v.strictObject({
      goal: v.optional(v.pipe(v.string(), v.maxLength(limits.longTextChars))), videos: v.optional(schema.count(1, 200)), from: v.optional(schema.count(1, 200)), mode: v.optional(v.picklist(['continue', 'fresh'])),
      beats: v.optional(v.array(v.pipe(v.string(), v.maxLength(limits.longTextChars)))),
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      if (view.session.kind === 'test') {
        // H3Test: the run is the server's: it asks for each video's words, renders, continues, and survives a restart; a number of
        // videos the user's request states is the run's, whatever was passed
        const shots = runShots(askedSize(context.request).videos, data.videos, data.beats?.length ?? 0, view.session.rows.length)
        let run = await setRunOn(sessionId, true, { ...data.goal !== undefined ? { goal: data.goal } : {}, ...shots !== undefined ? { shots } : {}, ...data.beats ? { beats: data.beats } : {}, ...data.mode ? { mode: data.mode } : {}, recipe: recipeNow(view) })
        // "carry on from video N": the videos after N are written again the new way and rendered again; N and above stay
        if (data.from !== undefined && data.from < view.session.rows.length) run = await replanRunFrom(sessionId, { from: data.from, rewrite: true, ...data.goal ? { feedback: data.goal } : {} })
        record('row', 'Auto on', run.shots ? `${run.shots} videos` : null)
        return { output: { ok: true, ...runReport(run, view.session.rows), brief: 'Auto is on: it asks you for each video\'s prompt when it is that video\'s turn. End your turn now.' } }
      }
      await change(() => ({ kind: 'autoAsked', at: Date.now() }))
      record('row', 'Asked for Auto', null)
      return { output: { ok: true, auto: 'on when this turn ends', note: 'The page switches Auto on once this turn ends: it renders the first row without a finished take, then carries the string on row by row until the user switches it off. End your turn now.' } }
    },
  })

  tool({
    name: 'move_row', input: v.strictObject({ row: schema.ref, to: schema.count(1, 200) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const before = await load()
      const { row, number } = rowNumbered(before.session.rows, data.row, 'move_row(row=2, to=1)')
      if (data.to > before.session.rows.length) throw new Teach(`The string has ${before.session.rows.length} rows: to is 1 to ${before.session.rows.length}.`, `move_row(row=${number}, to=${before.session.rows.length})`)
      if (data.to === number) return { output: { ok: true, row: number, note: 'It is already there.' } }
      const view = await change(() => ({ kind: 'moveRow', rowId: row.id, to: data.to - 1 }))
      record('row', `Moved row ${number}`, `to ${data.to}`)
      return { output: { ok: true, rows: view.session.rows.length, note: 'Rows below that continued another take must be rendered again; read_scratch() shows which.' } }
    },
  })

  tool({
    name: 'set_length', input: v.strictObject({ seconds: v.number() }),
    run: async ({ data }): Promise<AgentToolResult> => {
      // H3's frame grid rounds a length up to its next 17k+5 frames (15 s runs 362 frames, 15.08 s): anything within half a second
      // of the range is taken and lands on the grid; only a length H3 cannot run at all is refused
      // and never past what the video engine's card runs well (a longer clip gets much slower)
      const limits = await videoLimits()
      const top = Math.min(H3_SECONDS.max, limits.maxSeconds)
      if (!Number.isFinite(data.seconds) || data.seconds < H3_SECONDS.min - 0.5 || data.seconds > top + 0.5) {
        throw new Teach(`A row runs ${H3_SECONDS.min} to ${Math.round(top * 10) / 10} seconds here (${h3Frames(top, limits.maxFrames)} frames on H3's grid). ${limitsWhy(limits)}`, `set_length(seconds=${Math.min(top, Math.max(H3_SECONDS.min, Math.round(Number(data.seconds) || H3_SECONDS.default)))})`)
      }
      const before = await load()
      const view = await change(() => ({ kind: 'length', seconds: Math.min(top, Math.max(H3_SECONDS.min, data.seconds)) }))
      const seconds = view.session.video.seconds
      if (Math.abs(seconds - before.session.video.seconds) < 0.005) return { output: { ok: true, length: lengthWords(seconds), note: 'New rows already start at that length.' } }
      record('row', `New rows run ${secondsText(seconds)}`, `was ${secondsText(before.session.video.seconds)}`)
      const moved = view.session.rows.flatMap((row, index) => Math.abs(row.seconds - before.session.rows[index]!.seconds) > 0.005 ? [index + 1] : [])
      const old = takesAtAnotherLength(view)
      const crowded = view.session.rows.flatMap((row, index) => warningsOfRow(view.session, row, view.takes, limits.maxFrames).length ? [index + 1] : [])
      return {
        output: {
          ok: true, length: lengthWords(seconds), was: lengthWords(before.session.video.seconds), rows: view.session.rows.length, ...moved.length ? { rows_moved: rowsWords(moved) } : {},
          ...old.length ? { takes_at_the_old_length: old.map((take) => take.number) } : {},
          ...crowded.length ? { rows_with_warnings: crowded } : {},
          note: [
            `New rows start at ${secondsText(seconds)}. ${moved.length ? `Rows ${rowsWords(moved)} ran the old length and moved with it (their cuts in proportion); rows with a length of their own kept it.` : 'No row ran the old length: every row keeps its own.'}`,
            moved.length ? 'Their speech budget changed with it: read_scratch() and rewrite lines that no longer fit (or give a row the seconds its words need with set_row).' : '',
            old.length ? 'The takes made at another length than their row stay until deleted: delete_takes(other_length=true), then render_row from the top down.' : moved.length ? 'Render the moved rows again from the top down.' : '',
          ].filter(Boolean).join(' '),
        },
      }
    },
  })

  tool({
    name: 'remove_row', input: v.strictObject({ row: schema.ref }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const before = await load()
      const { row, number } = rowNumbered(before.session.rows, data.row, 'remove_row(row=2)')
      const view = await change(() => ({ kind: 'removeRow', rowId: row.id }))
      record('row', `Removed row ${number}`, null)
      return { output: { ok: true, rows: view.session.rows.length, note: number <= view.session.rows.length ? 'The rows below moved up; the one now under the gap must be rendered again to continue the row above.' : 'Removed.' } }
    },
  })
}


export { H3_SECTIONS, joinSections, promptSections, type H3Section } from '../../domain/h3test-sync'

/** A spoken line as it stands in a prompt: its whole sentence, where it sits, its speaker id, whether it gives the voice, its words. */
export type WrittenLine = { text: string; start: number; end: number; id: string; voiced: boolean; voice: string; words: string }
const LINE = /(?:<Subject \d+>\s*|[A-Z][\w'’-]*(?:\s[A-Z][\w'’-]*){0,2}\s*)?\((S\d+(?:,S\d+)*)\)([^<]*?)(?:<scenetrans>)?<d>\[[^\]]*\]\s*([\s\S]*?)<\/d>(?:<scenetrans>)?/g
export function writtenLines(text: string): WrittenLine[] {
  return [...text.matchAll(LINE)].map((match) => {
    const middle = match[2]!
    const voiced = /^\s*,/.test(middle)
    return { text: match[0], start: match.index!, end: match.index! + match[0].length, id: match[1]!, voiced, voice: voiced ? (/^\s*,\s*([^,]+),/.exec(middle)?.[1] ?? '').trim() : '', words: match[3]!.trim() }
  })
}
/** Where each sentence of a text ends (after its stop, or after a spoken line's </d>), in order. */
export function sentenceEnds(text: string): number[] {
  // a stop inside a spoken line is the line's own, not a sentence of the shot
  const spoken = [...text.matchAll(/<d>[\s\S]*?<\/d>/g)].map((match) => [match.index!, match.index! + match[0].length] as const)
  return [...text.matchAll(/(?:[.!?]|<\/d>)(?=\s+[A-Z<\[]|\s*$)/g)].map((match) => match.index! + match[0].length)
    .filter((end) => !spoken.some(([from, to]) => end > from && end < to))
}
/** A text's sentences as the tools number them from 1. */
export const sentencesOf = (text: string): string[] => { let from = 0; return sentenceEnds(text).map((end) => { const sentence = text.slice(from, end).trim(); from = end; return sentence }) }

/** Spoken forms written out in full, and how a person says them. */
const SPOKEN: [RegExp, string][] = [[/\bdo not\b/gi, "don't"], [/\bdoes not\b/gi, "doesn't"], [/\bdid not\b/gi, "didn't"], [/\bi am\b/gi, "I'm"], [/\bit is\b/gi, "it's"], [/\bthat is\b/gi, "that's"], [/\byou are\b/gi, "you're"], [/\bwe are\b/gi, "we're"], [/\bcannot\b/gi, "can't"], [/\bwill not\b/gi, "won't"], [/\bi will\b/gi, "I'll"], [/\bit will\b/gi, "it'll"], [/\bi have\b/gi, "I've"]]
/** The words as a person says them (contractions), keeping a capital at the start. */
export const asSaid = (words: string): string => {
  const said = SPOKEN.reduce((text, [pattern, form]) => text.replace(pattern, (found) => found[0] === found[0]!.toUpperCase() ? form[0]!.toUpperCase() + form.slice(1) : form), words)
  return said.charAt(0).toUpperCase() + said.slice(1)
}

/**
 * H3Test: the video Bit's turn works on, by session. It is the active video when the turn starts and stays that one for the whole
 * turn, whatever the user opens meanwhile; only Bit's own new_video and open_video move it.
 */
const turnVideos = processSingleton('video-scratch.h3test.turn-videos', () => new Map<string, { messageId: string; rowId: string }>())
/** H3Test: the requests (message ids) whose turn changed a prompt, opened another video or made one: the pending note leaves those alone. */
export const promptWritten = processSingleton('video-scratch.h3test.prompt-written', () => new Set<string>())
/**
 * A turn starts (its request `messageId`): the video its request names (`[Video N]`, put there when it was sent), else the active
 * one. Pinned once per request: the State, read first, and the tools agree, and the user opening another video changes nothing.
 */
export const pinTurnVideo = (session: ScratchSession, request: string, messageId: string) => {
  if (session.kind !== 'test' || !messageId || turnVideos.get(session.id)?.messageId === messageId) return
  const named = Number(/^\s*\[Video (\d+)\]/i.exec(request)?.[1] ?? 0)
  const row = (named ? session.rows[named - 1] : undefined) ?? session.rows.find((one) => one.id === session.activeRowId) ?? session.rows[0]
  if (row) turnVideos.set(session.id, { messageId, rowId: row.id })
}
/** The turn's video was deleted while it ran: said to Bit instead of writing into another video. */
const pinnedGone = (session: ScratchSession): boolean => { const pin = turnVideos.get(session.id); return Boolean(pin) && !session.rows.some((row) => row.id === pin!.rowId) }
export const releaseTurnVideo = (sessionId: string) => { turnVideos.delete(sessionId) }

/** H3Test: the video Bit works on: his turn's video while one runs, else the active one, else the first. */
export function openVideo(session: ScratchSession): ScratchRow | undefined {
  const pinned = turnVideos.get(session.id)?.rowId
  return session.rows.find((row) => row.id === pinned) ?? session.rows.find((row) => row.id === session.activeRowId) ?? session.rows[0]
}
