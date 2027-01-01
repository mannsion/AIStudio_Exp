import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { join } from 'node:path'
import { scratchAgentDocs as videoAgentDocs } from '../../../src/plugins/video/scratch/contracts/agent-docs.ts'
import { SCRATCH_TOOLS, TOOLSETS, WRITER, WRITER_TOOLS } from '../../../src/plugins/video/scratch/contracts/targets.ts'
import type { MediaItem, ScratchTake, ScratchView } from '../../../src/plugins/video/scratch/contracts/types.ts'
import { applyChange } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { emptyWords, newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { newRow } from '../../../src/plugins/video/scratch/domain/rows.ts'
import { layOutScript } from '../../../src/plugins/video/scratch/domain/script.ts'
import { binOf, etaSeconds, matchName, mediaNamed, rowNumbered, takeOfRow, Teach } from '../../../src/plugins/video/scratch/server/agent/handles.ts'
import { profileValues } from '../../../src/plugins/video/scratch/server/agent/profile.ts'
import { AUTO_REQUEST } from '../../../src/plugins/video/scratch/server/agent/tools.ts'
import { DEFAULT_VIDEO_LIMITS } from '../../../src/lib/video/h3-limits.ts'
import { videoToolsets } from '../../../src/plugins/video/scratch/server/agent/toolsets.ts'
import type { ToolsetContext } from '../../../src/server/agents/toolsets/types.ts'
import { findSection, parseAgentDoc } from '../../../src/lib/agent-docs/format.ts'
import { defaultAgentDocsDirectory } from '../../../src/server/agent-docs/defaults.ts'
import { testDocs } from '../../support/agent-docs.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const sorted = (names: Iterable<string>) => [...names].sort().join(',')

test('the catalog offers exactly the tools named in targets.ts, on the video-session subject, and the retired toolsets are gone', () => {
  const entry = TEST_CATALOG.toolsets.find((item) => item.id === TOOLSETS.scratch)!
  assert(entry, 'video-scratch is in the catalog')
  // Bit's tools, the script writer's own and Bit's two for handing it a task (Conductor makes those)
  assert(sorted(Object.keys(entry.tools)) === sorted([...SCRATCH_TOOLS, ...WRITER_TOOLS, WRITER.start, WRITER.report]), sorted(Object.keys(entry.tools)))
  assert(entry.subjects !== 'any' && entry.subjects.join() === 'video-session')
  const profile = TEST_CATALOG.agentProfiles.find((item) => item.id === 'video-scratch')!
  assert(profile.name === 'Bit' && profile.subject === 'video-session' && profile.required.join() === 'video-scratch' && profile.subjectImageSetup === true)
  assert(profile.optional.map((item) => `${item.id}:${item.on}`).join() === 'research:false', JSON.stringify(profile.optional))
  for (const id of ['video-pictures', 'video-judge', 'video-music', 'video-scout']) assert(!TEST_CATALOG.toolsets.some((item) => item.id === id), `${id} is retired`)
  for (const name of ['set_video', 'render', 'scout_models', 'judge_take', 'make_music', 'add_lora']) assert(!(name in entry.tools), `${name} is not offered`)
})

test('every catalog tool has a doc section ending in an Example call, the contract names the same sections, and the retired docs are gone', () => {
  const doc = parseAgentDoc(readFileSync(join(defaultAgentDocsDirectory(), `toolsets/${TOOLSETS.scratch}.md`), 'utf8'))
  const documented = doc.sections.filter((section) => section.name.startsWith('Tool: ')).map((section) => section.name.slice(6))
  assert(sorted(documented) === sorted(SCRATCH_TOOLS), sorted(documented))
  for (const name of documented) {
    const last = findSection(doc, `Tool: ${name}`)!.text.split('\n').at(-1)!
    assert(new RegExp(`Example: .*\`${name}\\(`).test(last), `${name} ends with an Example call: ${last.slice(-80)}`)
  }
  // the contract's required sections are the doc's; the script writer's tools are named too, worded in its own doc
  const contract = videoAgentDocs[`toolsets/${TOOLSETS.scratch}`].sections.filter((section) => section.name.startsWith('Tool: ') && section.required).map((section) => section.name.slice(6))
  const pointers = videoAgentDocs[`toolsets/${TOOLSETS.scratch}`].sections.filter((section) => section.name.startsWith('Tool: ') && !section.required).map((section) => section.name.slice(6))
  assert(sorted(pointers) === sorted([...WRITER_TOOLS, WRITER.start, WRITER.report]), sorted(pointers))
  assert(sorted(contract) === sorted(documented), sorted(contract))
  for (const id of ['profiles/video-scratch', 'toolsets/video-scratch', 'toolsets/video-writer']) assert(testDocs.ids.includes(id), id)
  // the script writer's doc: its own tools and Bit's two for it, each ending in an Example call
  const writer = parseAgentDoc(readFileSync(join(defaultAgentDocsDirectory(), 'toolsets/video-writer.md'), 'utf8'))
  const written = writer.sections.filter((section) => section.name.startsWith('Tool: ')).map((section) => section.name.slice(6))
  assert(sorted(written) === sorted([...WRITER_TOOLS, WRITER.start, WRITER.report]), sorted(written))
  for (const name of written) assert(new RegExp(`Example: .*\`${name}\\(`).test(findSection(writer, `Tool: ${name}`)!.text.split('\n').at(-1)!), `${name} ends with an Example call`)
  const writerContract = videoAgentDocs['toolsets/video-writer'].sections.map((section) => section.name)
  assert(sorted(writerContract) === sorted(writer.sections.map((section) => section.name)), sorted(writerContract))
  for (const id of ['toolsets/video-pictures', 'toolsets/video-judge', 'toolsets/video-music', 'toolsets/video-scout']) {
    assert(!testDocs.ids.includes(id) && !(id in videoAgentDocs), `${id} is retired`)
  }
})

/** The video engine's card as the tests take it: 24 GB, so a row runs at most 328 frames (13.67 s). */
const LIMITS = DEFAULT_VIDEO_LIMITS

/** A context with what registering the toolsets reads (no service is called until a tool runs). */
function context(): ToolsetContext {
  return {
    subject: { id: 's1' }, docs: testDocs, catalog: TEST_CATALOG, policies: TEST_POLICIES, tools: new Map(), toolsets: ['video-scratch'], images: true, services: {},
    request: 'Write the script: a coffee shop after closing, a soaked stranger knocks for one bag of grounds.',
    record: () => 'a', update: () => {}, signal: new AbortController().signal, calls: new Map(),
  } as unknown as ToolsetContext
}

test('the toolset registers every catalog tool with an Example and renders its instructions', async () => {
  const ctx = context()
  for (const toolset of videoToolsets) toolset.register?.(ctx)
  assert(sorted(ctx.tools.keys()) === sorted([...SCRATCH_TOOLS, ...WRITER_TOOLS]), sorted(ctx.tools.keys()))
  assert(WRITER_TOOLS.every((name) => ctx.tools.get(name)!.agent === WRITER.id) && SCRATCH_TOOLS.every((name) => ctx.tools.get(name)!.agent === undefined), 'the writer\'s tools are offered to it alone')
  // the script writer is Bit's subagent while its tools are offered; /tools turning one off takes it away
  const [writer] = await videoToolsets[0].subagents!(ctx)
  assert(writer && writer.id === WRITER.id && writer.start.name === WRITER.start && writer.report.name === WRITER.report && writer.instructions.includes('script writer') && writer.instructions.includes(String(TEST_POLICIES.video.scratch.script.rowsMax)), JSON.stringify(writer).slice(0, 300))
  assert(writer.waiting!.includes('{{task}}') && writer.finished!.includes('{{report}}') && writer.unreported!.length > 0 && /Example:/.test(writer.start.description))
  ctx.tools.delete('write_rows')
  assert((await videoToolsets[0].subagents!(ctx)).length === 0, 'no writer without its tools')
  for (const tool of ctx.tools.values()) assert(/Example:/.test(tool.description), `${tool.name} has an Example`)
  assert(videoToolsets.map((toolset) => toolset.id).join() === Object.values(TOOLSETS).join())
  // instructions may be async (the scratch toolset reads the session's kind first)
  const instructions = String(await videoToolsets[0].instructions?.(ctx))
  assert(instructions.length > 100 && instructions.includes('stitch'), 'the instructions render')
})

// ---- fixtures

const picture = (id: string, label: string, over: Partial<MediaItem> = {}): MediaItem => ({
  id, kind: 'picture', label, state: 'ready', createdAt: Number(id.replace(/\D/g, '')), error: null, origin: { by: 'upload', filename: null },
  file: { ext: 'png', type: 'image/png', bytes: 1, width: 1344, height: 768, seconds: null, audio: null }, ...over,
})
const take = (id: string, number: number, rowId: string | null, over: Partial<ScratchTake> = {}): ScratchTake => {
  const session = newSession({ id: 's1', name: 'x', mode: 'quality', now: 1 })
  return {
    id, rowId, number, createdAt: number, state: 'ready', error: null, clip: { task: 'frames', seconds: 5, width: 1344, height: 768, ...session.draft.parts },
    words: emptyWords(), prompt: 'a prompt', tuning: { mode: 'quality', quality: 'draft', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [], seed: number * 7, checkpoint: null },
    frames: 124, recipe: null, timings: { queuedAt: 0, startedAt: 1000, finishedAt: 121_000 }, seconds: 5.17, kept: false, judgement: null, files: { poster: true, last: true, sheet: true }, ...over,
  }
}
/** A string of three rows: row 1 opens on a picture and has a chosen take, row 2 continues it and has a running one, row 3 has nothing. */
function view(): ScratchView {
  const session = newSession({ id: 's1', name: 'June', mode: 'quality', now: 1 })
  const [one] = session.rows
  one!.first = 'm1'
  one!.words.shots[0]!.text = 'June walks along the wet pavement.'
  one!.words.style = 'Cinematic, live-action.'
  one!.chosenTakeId = 't1'
  const two = newRow('r2', 5, { shots: [{ id: 'x', at: 0, text: 'She slows beside the shop window.' }] })
  const three = newRow('r3', 5)
  session.rows.push(two, three)
  session.rules = [{ id: 'r1', text: 'Always 16:9.' }]
  const t2 = take('t2', 2, 'r2', { state: 'running', timings: { queuedAt: 0, startedAt: Date.now() - 20_000, finishedAt: null }, seconds: null })
  return { session, media: [picture('m2', 'June walking'), picture('m1', 'Wet street')], takes: [take('t1', 1, one!.id), t2], jobs: [] }
}

test('the profile\'s Instructions and State render with their values: rows by number, pictures by number, no ids', () => {
  const values = profileValues(view(), [{ id: 'j', ownerId: 't2', outputId: 't2', kind: 'generate', phase: 'running', running: true, stage: 'Sampling', progress: { value: 12, max: 20 }, startedAt: 1, finishedAt: null, error: null }], LIMITS)
  for (const name of Object.keys(videoAgentDocs['profiles/video-scratch'].sections[0].values!)) assert(Object.hasOwn(values, name), `the profile gives ${name}`)
  const instructions = testDocs.render('profiles/video-scratch', 'Instructions', values)
  const state = testDocs.render('profiles/video-scratch', 'State', values)
  assert(instructions.includes('You are Bit') && instructions.includes('cannot change the models'), 'Instructions render')
  assert(state.includes('Session "June"') && state.includes('Row 1') && state.includes('Row 3'), state)
  assert(state.includes('opens on #1 Wet street (picture)'), 'row 1 names its picture by number')
  assert(state.includes('continues row 1 with its sound'), state)
  assert(state.includes('Take 1 · ready') && state.includes('chosen') && state.includes('Take 2 · running (Sampling · step 12/20'), state)
  assert(state.includes('- #2 June walking (picture)') && state.includes('Always 16:9.') && state.includes('Running now:') && state.includes('row 2 take 2'), state)
  assert(state.includes('Row 3: Row 2 has no finished take to continue yet'), state)
  assert(!state.includes('m1') && !state.includes('t1') && !state.includes('r2'), 'no ids in what Bit reads')
  const empty = profileValues({ ...view(), session: { ...view().session, rows: [] }, media: [], takes: [] }, [], LIMITS)
  const text = testDocs.render('profiles/video-scratch', 'State', empty)
  assert(empty.rows === null && empty.pictures === null && empty.work === null && text.includes('The string has no rows yet.') && text.includes('Nothing is running.'), text)
})

test('rows, takes and pictures are named forgivingly and mistakes teach the fix', () => {
  const v = view()
  assert(rowNumbered(v.session.rows, 2).number === 2 && rowNumbered(v.session.rows, '2').number === 2 && rowNumbered(v.session.rows, 'row 3').number === 3 && rowNumbered(v.session.rows, '#1').row.id === v.session.rows[0]!.id)
  for (const bad of [0, 4, 'two']) {
    try { rowNumbered(v.session.rows, bad); assert(false, 'should refuse') } catch (error) { assert(error instanceof Teach && error.fix.length > 0 && error.message.includes('rows 1 to 3'), String(error)) }
  }
  const [one, two] = v.session.rows
  assert(takeOfRow(v.takes, one!, 1, 1).id === 't1' && takeOfRow(v.takes, two!, 2, 'take 2').id === 't2')
  try { takeOfRow(v.takes, one!, 1, 2); assert(false, 'a take of another row') } catch (error) { assert(error instanceof Teach && error.message.includes('Its takes are 1') && error.fix === 'choose_take(row=1, take=1)', String(error)) }
  const media = v.media
  assert(binOf(media).map((entry) => entry.item.id).join() === 'm1,m2', 'oldest first')
  const opts = { example: 'use_first_picture(item="#1")' }
  assert(mediaNamed(media, '#2', opts).item.id === 'm2' && mediaNamed(media, 2, opts).item.id === 'm2' && mediaNamed(media, 'june', opts).item.id === 'm2' && mediaNamed(media, 'WET-street', opts).item.id === 'm1')
  for (const bad of ['#9', 'nothing like it']) {
    try { mediaNamed(media, bad, opts); assert(false, 'should refuse') } catch (error) { assert(error instanceof Teach && error.fix.length > 0 && error.message.length > 0, String(error)) }
  }
  try { mediaNamed(media, 1, { ...opts, kinds: ['video'] }); assert(false, 'wrong kind') } catch (error) { assert(error instanceof Teach && error.message.includes('is a picture'), String(error)) }
  try { mediaNamed([picture('m3', 'Busy', { state: 'running' })], 1, { ...opts, ready: true }); assert(false, 'not ready') } catch (error) { assert(error instanceof Teach && error.message.includes('still being made')) }
  assert(matchName(['Anime Style', 'Anime Realism'], 'anime', (name) => [name]).many.length === 2)
})

test('a running take\'s time left comes from this session\'s finished takes of the same shape', () => {
  const recipe = { mode: 'quality', task: 'frames' as const, workflow: 'minimax-h3-fl2va', model: 'm.safetensors', steps: 20, sampler: 'res_multistep', scheduler: 'simple', shift: null, loras: [] }
  const finished = take('t1', 1, null, { recipe }), running = take('t2', 2, null, { state: 'running', recipe, timings: { queuedAt: 0, startedAt: 0, finishedAt: null }, seconds: null })
  assert(etaSeconds(running, [finished, running], 30_000) === 90, 'two minutes on average, thirty seconds gone')
  assert(etaSeconds(running, [running], 30_000) === null, 'nothing to go by')
  assert(etaSeconds(running, [take('t3', 3, null, { recipe, tuning: { ...finished.tuning, mode: 'turbo' } }), running], 30_000) === null, 'another mode is not alike')
})

// ---- the tools on a fake service

/** The tools on a fake service that keeps one session: every tool the toolset registers, run the way Conductor would (input parsed first). */
/** The string with only its first row (a new session's), nothing made yet. */
function oneRow(): ScratchView {
  const start = view()
  return { ...start, session: { ...start.session, rows: start.session.rows.slice(0, 1) }, takes: [], media: [] }
}

/** `request` is the user's message the turn answers: an Auto mode request lets Bit render (`scratchGate`). */
function toolkit(start: ScratchView = { ...view(), takes: [], media: [] }, request?: string) {
  const state = { view: start, rendered: [] as { rowId: string; variations?: number }[], cancelled: [] as string[], stitches: 0, pictures: [] as unknown[] }
  const service = {
    view: async () => state.view,
    jobs: () => [],
    wait: async () => {
      state.view = { ...state.view, takes: state.view.takes.map((item) => item.state === 'queued' || item.state === 'running' ? { ...item, state: 'ready' as const, seconds: 5 } : item) }
      return []
    },
    videoOptions: async () => ({ loras: [], embeddings: ['minimaxh3_bullet_time', 'minimaxh3_spiral_ascent'], checkpoints: [] }),
    change: async (_id: string, change: Parameters<typeof applyChange>[1]) => {
      const session = applyChange(state.view.session, change)
      state.view = { ...state.view, session: { ...session, revision: session.revision + 1 } }
      return state.view.session
    },
    makePicture: async (_id: string, input: { prompt: string; count?: number; label?: string }) => {
      state.pictures.push(input)
      const item = picture(`m${20 + state.pictures.length}`, input.label ?? 'Picture')
      state.view = { ...state.view, media: [...state.view.media, item] }
      return [item]
    },
    renderRow: async (_id: string, rowId: string, input: { variations?: number } = {}) => {
      const rows = state.view.session.rows
      const index = rows.findIndex((row) => row.id === rowId)
      const above = index > 0 ? rows[index - 1]! : null
      if (above && !state.view.takes.some((item) => item.id === above.chosenTakeId && item.state === 'ready')) throw new Error(`Row ${index} has no finished take to continue yet.`)
      state.rendered.push({ rowId, ...input })
      const made = Array.from({ length: input.variations ?? 1 }, (_, at) => take(`n${state.view.takes.length + at + 1}`, state.view.takes.length + at + 1, rowId, { state: 'queued', seconds: null }))
      state.view = { ...state.view, takes: [...state.view.takes, ...made] }
      return made
    },
    chooseTake: async (id: string, rowId: string, takeId: string) => service.change(id, { kind: 'row', rowId, row: { chosenTakeId: takeId } }),
    applyScript: async () => {
      const done = layOutScript(state.view.session, state.view.takes, 5)
      state.view = { ...state.view, session: { ...done.session, revision: done.session.revision + 1 } }
      return done
    },
    deleteTake: async (_id: string, takeId: string) => {
      const rows = state.view.session.rows.map((row) => row.chosenTakeId === takeId ? { ...row, chosenTakeId: null } : row)
      state.view = { ...state.view, takes: state.view.takes.filter((item) => item.id !== takeId), session: { ...state.view.session, rows } }
    },
    cancelTake: async (_id: string, takeId: string) => {
      state.cancelled.push(takeId)
      state.view = { ...state.view, takes: state.view.takes.map((item) => item.id === takeId ? { ...item, state: 'cancelled' as const } : item) }
    },
    stitch: async () => {
      state.stitches++
      const item: MediaItem = { ...picture('m90', 'Stitched string'), kind: 'video', origin: { by: 'stitch', takes: [] }, file: { ext: 'mp4', type: 'video/mp4', bytes: 1, width: 1344, height: 768, seconds: 10, audio: true } }
      state.view = { ...state.view, media: [...state.view.media, item] }
      return item
    },
  }
  const ctx = { ...context(), ...request ? { request } : {}, services: { plugins: { owner: 'video', own: () => ({ scratch: { service } }) } } } as unknown as ToolsetContext
  for (const toolset of videoToolsets) toolset.register?.(ctx)
  let calls = 0
  const run = async (name: string, args: Record<string, unknown>) => {
    const tool = ctx.tools.get(name)!
    assert(tool, `${name} is offered`)
    const result = await tool.run({ data: (await import('valibot')).parse(tool.input, args), toolCallId: `call${calls++}` })
    return result.output as Record<string, unknown>
  }
  return { state, run, ctx }
}

test('add_row and write_row write a row\'s words by number, answer what still keeps it from rendering, and set_row changes its seed and sound (every row runs the string\'s length)', async () => {
  const { state, run } = toolkit(oneRow())
  const first = await run('write_row', { row: 1, style: 'Cinematic, live-action.', shot: 'June walks along the wet pavement toward the camera.', soundscape: 'Close splash of boots in puddles and rain on the awning.', embeddings: 'bullet time' })
  assert(first.ok === true && JSON.stringify(first.wrote) === '["style","soundscape","embeddings","shot 1"]', JSON.stringify(first))
  const words = state.view.session.rows[0]!.words
  assert(words.style === 'Cinematic, live-action.' && words.shots[0]!.text.startsWith('June walks') && words.embeddings.join() === 'minimaxh3_bullet_time', JSON.stringify(words))
  const added = await run('add_row', { shot: 'She slows beside the shop window.', carry_audio: false, style: 'Cinematic, live-action.' })
  assert(added.ok === true && added.row === 2 && state.view.session.rows.length === 2, JSON.stringify(added))
  const second = state.view.session.rows[1]!
  assert(second.seconds === state.view.session.video.seconds && !second.carryAudio && second.words.shots[0]!.text.startsWith('She slows'), JSON.stringify(second))
  const longer = await run('add_row', { shot: 'x', seconds: 12 })
  assert(longer.ok === false && String(longer.error).includes('string\'s length'), JSON.stringify(longer))
  const between = await run('add_row', { after: 1, shot: 'A cut-in row.' })
  assert(between.row === 2 && state.view.session.rows[1]!.words.shots[0]!.text === 'A cut-in row.' && state.view.session.rows.length === 3)
  const set = await run('set_row', { row: 3, seed: 5, carry_audio: true })
  assert(set.ok === true && state.view.session.rows[2]!.seed === 5 && state.view.session.rows[2]!.carryAudio, JSON.stringify(set))
  await run('set_row', { row: 3, seed: -1 })
  assert(state.view.session.rows[2]!.seed === null, 'seed -1 is a new seed every take')
  const read = await run('read_scratch', { row: 1 })
  const rows = read.rows as Record<string, unknown>[]
  assert(rows.length === 3 && (rows[0]!.words as Record<string, unknown>).style === 'Cinematic, live-action.' && String(read.prompt_sent).includes('June walks'), JSON.stringify(read).slice(0, 400))
  assert(Array.isArray(rows[1]!.words), 'rows other than the asked one read in short')
})

test('row tools refuse what cannot be done and name the corrected call', async () => {
  const { run } = toolkit(oneRow())
  const noRow = await run('write_row', { row: 4, shot: 'x' })
  assert(noRow.ok === false && String(noRow.error).includes('rows 1 to 1') && typeof noRow.fix === 'string', JSON.stringify(noRow))
  const nothing = await run('write_row', { row: 1 })
  assert(nothing.ok === false && String(nothing.fix).startsWith('write_row('), JSON.stringify(nothing))
  const embed = await run('write_row', { row: 1, embeddings: 'no such thing' })
  assert(embed.ok === false && String(embed.error).includes('No effect matches'), JSON.stringify(embed))
  const long = await run('set_row', { row: 1, seconds: 12 })
  assert(long.ok === false && String(long.error).includes('string\'s length') && String(long.fix).startsWith('set_length('), JSON.stringify(long))
  const carry = await run('set_row', { row: 1, carry_audio: false })
  assert(carry.ok === false && String(carry.error).includes('no row above'), JSON.stringify(carry))
  const voice = await run('say', { row: 1, speaker: 'S1', words: 'Hello.' })
  assert(voice.ok === false && String(voice.fix).startsWith('set_speaker(name=') && String(voice.error).includes('no voices yet'), JSON.stringify(voice))
  const lastRow = await run('remove_row', { row: 1 })
  assert(lastRow.ok !== false, `removing the only row leaves an empty one: ${JSON.stringify(lastRow)}`)
  const badCut = await run('cut_to', { row: 1, at: 99, text: 'x' })
  assert(badCut.ok === false && String(badCut.error).includes('between 0 and'), JSON.stringify(badCut))
})

test('cut_to, set_speaker, say and unsay write a row\'s shots and lines, and uncut moves the dialogue back', async () => {
  const { state, run } = toolkit()
  await run('write_row', { row: 1, shot: 'June stands at the door.' })
  const cut = await run('cut_to', { row: 1, at: 3, text: 'A close-up of her hand on the handle.' })
  assert(cut.ok === true && cut.shot === 2, JSON.stringify(cut))
  assert((await run('set_speaker', { id: '1', voice: 'a young woman, warm low voice, soft London accent' })).ok === true)
  const said = await run('say', { row: 1, speaker: 's1', words: 'Got it.', shot: 2 })
  assert(said.ok === true && said.line === 1 && state.view.session.rows[0]!.words.lines[0]!.shot === 2 && String(said.speech).startsWith('2 of about'), JSON.stringify(said))
  const un = await run('uncut', { row: 1, shot: 2 })
  assert(un.ok === true && state.view.session.rows[0]!.words.shots.length === 1 && state.view.session.rows[0]!.words.lines[0]!.shot === 1, JSON.stringify(un))
  assert((await run('unsay', { row: 1, line: 1 })).ok === true && state.view.session.rows[0]!.words.lines.length === 0)
})

test('move_row and remove_row work the string by number', async () => {
  const { state, run } = toolkit(oneRow())
  await run('write_row', { row: 1, shot: 'one' })
  await run('add_row', { shot: 'two' })
  await run('add_row', { shot: 'three' })
  const moved = await run('move_row', { row: 3, to: 1 })
  assert(moved.ok === true && state.view.session.rows.map((row) => row.words.shots[0]!.text).join() === 'three,one,two', JSON.stringify(moved))
  const outside = await run('move_row', { row: 1, to: 9 })
  assert(outside.ok === false && String(outside.error).includes('3 rows'), JSON.stringify(outside))
  const removed = await run('remove_row', { row: 1 })
  assert(removed.ok === true && state.view.session.rows.map((row) => row.words.shots[0]!.text).join() === 'one,two', JSON.stringify(removed))
})

test('make_first_picture is refused (Bit never renders in Scratch, Auto mode included); use_first_picture takes one from the pictures', async () => {
  const { state, run } = toolkit({ ...view(), takes: [], media: [picture('m3', 'Old street')] })
  const made = await run('make_first_picture', { prompt: 'A woman in a yellow raincoat on a wet pavement at dusk' })
  assert(made.ok === false && String(made.error).includes('renders only in Auto') && state.pictures.length === 0, JSON.stringify(made))
  const auto = await toolkit({ ...view(), takes: [], media: [] }, `${AUTO_REQUEST}: carry the string on.`).run('make_first_picture', { prompt: 'A street' })
  assert(auto.ok === false && String(auto.error).includes('Auto mode'), JSON.stringify(auto))
  const used = await run('use_first_picture', { item: 'old street' })
  assert(used.ok === true && state.view.session.rows[0]!.first === 'm3', JSON.stringify(used))
  const bad = await run('use_first_picture', { item: '#9' })
  assert(bad.ok === false && String(bad.error).includes('no item #9'), JSON.stringify(bad))
  const video = toolkit({ ...view(), takes: [], media: [{ ...picture('m5', 'A clip'), kind: 'video' }] })
  const wrong = await video.run('use_first_picture', { item: '#1' })
  assert(wrong.ok === false && String(wrong.error).includes('is a video'), JSON.stringify(wrong))
})

test('render_row renders only in Auto mode, in order: a later row waits for the row above\'s chosen take, and says which call to make first', async () => {
  const start = { ...view(), takes: [], media: [picture('m1', 'Wet street')] }
  start.session.rows[0]!.chosenTakeId = null
  const refused = await toolkit(start).run('render_row', { row: 1 })
  assert(refused.ok === false && String(refused.error).includes('renders only in Auto'), JSON.stringify(refused))
  const { state, run } = toolkit(start, `${AUTO_REQUEST}: carry the string on.`)
  const early = await run('render_row', { row: 2 })
  assert(early.ok === false && early.fix === 'render_row(row=1)' && String(early.error).includes('Row 1 has no finished take'), JSON.stringify(early))
  const empty = await run('render_row', { row: 3 })
  assert(empty.ok === false, 'row 3 cannot render either')
  const tooMany = await run('render_row', { row: 1, takes: 9 })
  assert(tooMany.ok === false && String(tooMany.error).includes('at most'), JSON.stringify(tooMany))
  const done = await run('render_row', { row: 1, takes: 2 })
  assert(done.ok === true && (done.takes as unknown[]).length === 2 && state.rendered[0]!.variations === 2, JSON.stringify(done))
  assert(JSON.stringify(done.takes).includes('"row":1') && JSON.stringify(done.takes).includes('"state":"queued"'), JSON.stringify(done.takes))
})

test('wait follows the running takes and cancel stops them by row or take', async () => {
  const running = { ...view(), media: [picture('m1', 'Wet street')] }
  const { state, run } = toolkit(running)
  const idle = await toolkit({ ...view(), takes: [], media: [] }).run('wait', {})
  assert(idle.ok === true && idle.running === 0)
  const cancelled = await run('cancel', { row: 2 })
  assert(cancelled.ok === true && JSON.stringify(cancelled.stopped) === '[2]' && state.cancelled.join() === 't2', JSON.stringify(cancelled))
  const nothing = await run('cancel', {})
  assert(nothing.ok === false && String(nothing.error).includes('Nothing to stop'), JSON.stringify(nothing))
  const again = toolkit(running)
  const waited = await again.run('wait', { ms: 500 })
  assert(waited.ok === true && waited.running === 0 && JSON.stringify(waited.takes).includes('"state":"ready"'), JSON.stringify(waited))
})

test('choose_take switches a row\'s take, refuses an unfinished or foreign one, and names the rows below that must be rendered again', async () => {
  const v = view()
  const [one, two] = v.session.rows
  // row 2 was made from take 1 and is chosen; row 1 gets a second take
  const second = take('t3', 3, one!.id)
  const t2 = take('t2', 2, two!.id, { clip: { ...take('x', 9, null).clip, continueFrom: { key: 'take:t1', audio: true } } })
  two!.chosenTakeId = 't2'
  const { state, run } = toolkit({ ...v, takes: [v.takes[0]!, t2, second], media: [] })
  const foreign = await run('choose_take', { row: 1, take: 2 })
  assert(foreign.ok === false && String(foreign.error).includes('has no take 2'), JSON.stringify(foreign))
  const unfinished = toolkit({ ...v, takes: [v.takes[0]!, take('t4', 4, one!.id, { state: 'running', seconds: null })], media: [] })
  const notReady = await unfinished.run('choose_take', { row: 1, take: 4 })
  assert(notReady.ok === false && notReady.fix === 'wait()', JSON.stringify(notReady))
  const chosen = await run('choose_take', { row: 1, take: 3 })
  assert(chosen.ok === true && chosen.chosen === 3 && state.view.session.rows[0]!.chosenTakeId === 't3', JSON.stringify(chosen))
  assert(JSON.stringify(chosen.render_again) === '[2]' && String(chosen.note).includes('render them again'), JSON.stringify(chosen))
})

test('stitch joins the chosen takes, and is refused with the rows that lack one', async () => {
  const v = view()
  const missing = toolkit({ ...v, media: [] })
  const refused = await missing.run('stitch', {})
  assert(refused.ok === false && String(refused.error).includes('Row 2 has no chosen finished take') && missing.state.stitches === 0, JSON.stringify(refused))
  const [one, two, three] = v.session.rows
  const finished = [take('t1', 1, one!.id), take('t2', 2, two!.id), take('t3', 3, three!.id)]
  two!.chosenTakeId = 't2'; three!.chosenTakeId = 't3'
  const { state, run } = toolkit({ ...v, takes: finished, media: [] })
  const done = await run('stitch', {})
  assert(done.ok === true && state.stitches === 1 && String(done.stitched).includes('Stitched string (video)'), JSON.stringify(done))
  const read = await run('read_scratch', {})
  assert(String(read.stitched).includes('Stitched string'), JSON.stringify(read.stitched))
})

test('set_speaker casts a voice for the whole string, say takes it by name with an action, and every row\'s prompt says it at its first line', async () => {
  const { state, run } = toolkit()
  const cast = await run('set_speaker', { name: 'June', voice: 'a woman in her thirties with a low, warm voice and a soft London accent.' })
  assert(cast.ok === true && cast.id === 'S1' && state.view.session.cast.length === 1 && state.view.session.cast[0]!.name === 'June', JSON.stringify(cast))
  const again = await run('set_speaker', { name: 'june', voice: 'a woman in her thirties with a low, warm voice' })
  assert(again.id === 'S1' && state.view.session.cast.length === 1 && state.view.session.cast[0]!.voice === 'a woman in her thirties with a low, warm voice', 'the same name recasts the same voice')
  await run('set_speaker', { name: 'the stranger', voice: 'a man in his sixties, gravelly and slow' })
  assert(state.view.session.cast.map((speaker) => speaker.id).join() === 'S1,S2', JSON.stringify(state.view.session.cast))
  await run('write_row', { row: 1, shot: 'June stands behind the counter.', soundscape: 'Rain on the window and the hum of the fridge.' })
  const said = await run('say', { row: 1, speaker: 'june', action: 'looks up from the till', words: 'We are closed' })
  assert(said.ok === true && !said.warnings, JSON.stringify(said))
  await run('say', { row: 1, speaker: 'The Stranger', words: 'Not for me.' })
  await run('say', { row: 2, speaker: 'S1', words: 'Then come in.' })
  const one = String((await run('read_scratch', { row: 1 })).prompt_sent)
  assert(one.includes('June (S1), a woman in her thirties with a low, warm voice, looks up from the till and says: <d>[English] We are closed.</d>'), one)
  assert(one.includes('The stranger (S2), a man in his sixties, gravelly and slow, says: <d>[English] Not for me.</d>'), one)
  const two = String((await run('read_scratch', { row: 2 })).prompt_sent)
  assert(two.includes('June (S1), a woman in her thirties with a low, warm voice, says: <d>[English] Then come in.</d>'), `row 2 says the same voice: ${two}`)
  const unknown = await run('say', { row: 1, speaker: 'Mara', words: 'Hello.' })
  assert(unknown.ok === false && String(unknown.error).includes('S1 June') && String(unknown.fix).startsWith('set_speaker('), JSON.stringify(unknown))
  const long = await run('say', { row: 1, speaker: 'S2', words: Array.from({ length: 12 }, () => 'word').join(' ') })
  assert(Array.isArray(long.warnings) && String(long.warnings).includes('holds about'), `a line over the row's budget warns: ${JSON.stringify(long)}`)
  const read = await run('read_scratch', {})
  assert(Array.isArray(read.cast) && String(read.cast).includes('S2 the stranger'), JSON.stringify(read.cast))
})

test('set_length changes every row\'s length and names the takes made at the old one; delete_takes(other_length) clears them', async () => {
  const { state, run } = toolkit(view())
  const changed = await run('set_length', { seconds: 8 })
  const seconds = state.view.session.video.seconds
  assert(changed.ok === true && seconds > 7.9 && state.view.session.rows.every((row) => row.seconds === seconds) && JSON.stringify(changed.takes_at_the_old_length) === '[1,2]', JSON.stringify(changed))
  const same = await run('set_length', { seconds: 8 })
  assert(same.ok === true && String(same.note).includes('already'), JSON.stringify(same))
  // never past what the video engine's card runs well (a 24 GB card: 328 frames, 13.67 s)
  const outside = await run('set_length', { seconds: 30 })
  assert(outside.ok === false && String(outside.fix).startsWith('set_length(seconds=13.6'), JSON.stringify(outside))
  // the longest length reads as it runs (328 frames, 13.67 s), and that number, or 13.7, is taken back as the same length
  const longest = await run('set_length', { seconds: 13.7 })
  assert(longest.ok === true && String(longest.length).startsWith('13.67 s (328 frames)'), JSON.stringify(longest))
  const again = await run('set_length', { seconds: 13.67 })
  assert(again.ok === true && String(again.note).includes('already'), JSON.stringify(again))
  await run('set_length', { seconds: 8 })
  const vague = await run('delete_takes', {})
  assert(vague.ok === false && String(vague.fix).startsWith('delete_takes('), JSON.stringify(vague))
  const cleared = await run('delete_takes', { other_length: true })
  assert(cleared.ok === true && JSON.stringify(cleared.deleted) === '[1,2]' && state.view.takes.length === 0 && JSON.stringify(cleared.rows_without_a_take) === '[1,2,3]', JSON.stringify(cleared))
  const none = await run('delete_takes', { other_length: true })
  assert(none.ok === false && String(none.error).includes('already runs'), JSON.stringify(none))
})

test('beat and ends are each row\'s place in the story: the next row starts from the take\'s described last frame, else the planned ends, and words that tell a row above again are warned', async () => {
  const { state, run } = toolkit(view())
  const spine = await run('write_row', { row: 1, beat: 'June walks home through the rain.', ends: 'June stands at the shop window, staring at a red dress.' })
  assert(spine.ok === true && JSON.stringify(spine.wrote) === '["beat","ends"]' && state.view.session.rows[0]!.beat === 'June walks home through the rain.', JSON.stringify(spine))
  // row 1's walk told again beside the new idea: the clause is caught though the sentence is mostly new
  const told = await run('write_row', { row: 2, shot: 'June walks along the wet pavement as a red umbrella tumbles down beside her.' })
  assert(String(told.starts_from).startsWith('June stands at the shop window'), JSON.stringify(told))
  assert((told.warnings as string[] | undefined)?.some((line) => line.startsWith('Tells row 1 again: "June walks along')), JSON.stringify(told))
  // where row 1 ends is not a repeat, and the new beat after it is clean ("walked" and "walks" read alike all the same)
  const moved = await run('write_row', { row: 2, beat: 'She goes inside to ask about the dress.', ends: 'June at the counter, the dress held up.', shot: 'June stands at the shop window staring at the red dress. She pushes the door open and steps inside.' })
  assert(moved.ok === true && JSON.stringify(moved.wrote) === '["beat","ends","shot 1"]' && !(moved.warnings as string[] | undefined)?.some((line) => line.startsWith('Tells row')), JSON.stringify(moved))
  const again = await run('add_row', { shot: 'June walked along the wet pavement.', beat: 'x' })
  assert(again.row === 4 && (again.warnings as string[] | undefined)?.some((line) => line.startsWith('Tells row 1 again')), JSON.stringify(again))
  await run('remove_row', { row: 4 })
  // the take's described last frame wins over the plan
  const ending = { state: 'ready', at: 1, model: 'test', caption: 'A woman in a yellow raincoat under a flickering neon sign.', tags: [] } as unknown as ScratchTake['ending']
  state.view = { ...state.view, takes: state.view.takes.map((item) => item.id === 't1' ? { ...item, ending } : item) }
  const read = await run('read_scratch', { row: 2 })
  const rows = read.rows as Record<string, unknown>[]
  assert(rows[0]!.beat === 'June walks home through the rain.' && String(rows[0]!.take_really_ends_on).startsWith('A woman in a yellow raincoat') && String(rows[1]!.starts_from).startsWith('A woman in a yellow raincoat'), JSON.stringify(rows.slice(0, 2)).slice(0, 600))
  const text = testDocs.render('profiles/video-scratch', 'State', profileValues(state.view, [], LIMITS))
  assert(text.includes('beat: "June walks home through the rain."') && text.includes('its take really ends on: "A woman in a yellow raincoat') && text.includes('Row 3 · beat: not written'), text)
})

test('the script writer plans the whole story, then writes it in batches checked in code; apply_script lays out what exists and names what is not written; the State and the pending note say the same', async () => {
  const { state, run, ctx } = toolkit(oneRow())
  await run('set_length', { seconds: LIMITS.maxSeconds })
  const read = await run('read_string', {})
  const string = read.string as Record<string, unknown>
  assert(read.ok === true && (read.rows as unknown[]).length === 1 && read.script === null && String(read.concept).startsWith('Write the script') && String(read.size_asked).startsWith('none stated') && String(read.next).startsWith('plan_script(') && /\b(2\d|3\d) in a later row/.test(String(string.speech)), JSON.stringify(read).slice(0, 600))
  const cast = [
    { id: 'S1', name: 'June', look: 'a woman in her thirties in a green apron', voice: 'a woman with a low warm voice' },
    { id: 'S2', name: 'Tom', look: 'a soaked man in a grey coat', voice: 'a hoarse man in his fifties' },
  ]
  const one = {
    beat: 'June counts the takings alone after closing.', cause: 'The shop has just closed.', opens: 'June stands behind the counter of an empty coffee shop at night.',
    ends: 'June stands at the till with a stack of notes, looking at the door.', in_frame: ['June'],
    events: [{ do: 'June counts banknotes into the till drawer, the coins clinking.' }, { do: 'A knock rattles the glass door and June looks up.' }],
    soundscape: 'Rain on the window, the hum of the fridge, close clinks of coins.',
  }
  const two = {
    cause: 'The knock at the door.', opens: 'June stands at the till looking at the door.',
    ends: 'Tom stands on the mat inside the door, dripping, June beside him.', in_frame: 'June, Tom',
    events: [{ speaker: 'Tom', action: 'leans to the glass', say: 'Only a bag of grounds, please.' }, { do: 'June crosses to the door and unlocks it, the bolt clacking.' }, { speaker: 'S1', action: 'pulls the door open', say: 'Come in out of the rain.' }],
    soundscape: 'Rain hammering outside, the bell over the door jingling close.',
  }
  const three = {
    cause: 'Tom is inside and asked for grounds.', opens: 'Tom stands on the mat inside the door, dripping, June beside him.', ends: 'Tom holds the bag at the door, June behind the counter.', in_frame: ['June', 'Tom'],
    events: [{ do: 'June scoops coffee grounds into a paper bag behind the counter, the scoop rasping.' }, { speaker: 'June', action: 'holds the bag out', say: 'Here, it\'s on the house.' }],
    soundscape: 'Rain outside, the rustle of the paper bag close.',
  }
  const logline = 'After closing, June lets a soaked stranger in for one bag of coffee.'
  const planned = await run('plan_script', { logline, cast, beats: [one.beat, 'Tom asks for one bag of grounds and June lets him in.', 'June gives Tom the bag of grounds for free.'] })
  assert(planned.ok === true && planned.rows === 3 && String(planned.note).includes('write_rows(from=1, rows=[...]) with rows 1 to 3') && String(planned.note).includes('Do not report'), JSON.stringify(planned))
  assert(state.view.session.script!.rows.every((row) => !row.written) && state.view.session.script!.request.startsWith('Write the script'), 'planned rows hold their beat only')
  const early = await run('write_rows', { from: 3, rows: [three] })
  assert(early.ok === false && String(early.error).includes('Row 1 is not written yet') && String(early.fix) === 'write_rows(from=1, rows=[...])', JSON.stringify(early))
  const bad = await run('write_rows', { from: 1, rows: [one, { ...two, in_frame: ['June'], events: [{ do: 'June counts banknotes into the till drawer as the rain falls.' }, ...two.events] }] })
  const problems = (bad.problems ?? []) as string[]
  assert(bad.ok === false && problems.some((line) => line.startsWith('Row 2 tells row 1 again')) && problems.some((line) => line.includes('Tom speaks on screen but is not in in_frame')) && String(bad.note).includes('2 more tries'), JSON.stringify(bad))
  assert(state.view.session.script!.rows.every((row) => !row.written), 'rows sent back are not kept')
  const kept = await run('write_rows', { from: 1, rows: [one, two] })
  const script = state.view.session.script!
  assert(kept.ok === true && kept.written === '2 of 3' && String(kept.note).includes('write_rows(from=3, rows=[...])') && String(kept.row_2_ends).startsWith('Tom stands') && script.rows[1]!.written && script.rows[1]!.beat.startsWith('Tom asks') && !script.rows[2]!.written, JSON.stringify(kept))
  assert(script.rows[1]!.inFrame.join() === 'June,Tom' && (script.rows[1]!.events[0] as { speaker: string }).speaker === 'S2', 'names and lists are read forgivingly')
  const midway = testDocs.render('profiles/video-scratch', 'State', profileValues(state.view, [], LIMITS))
  assert(midway.includes('3 rows planned · 2 written: rows 3 are not written yet') && midway.includes('write_script(task="Continue the script: write rows 3."'), midway)
  // laid out half way: every row of the story is on the page, the planned one with its beat only, and the answer hands it back
  const half = await run('apply_script', {})
  assert(half.ok === true && half.planned_not_written === '3' && JSON.stringify(half.wrote) === '[1,2]' && String(half.note).includes('write_script(task="Continue the script: write rows 3.", wait=true)') && state.view.session.rows.length === 3 && state.view.session.rows[2]!.beat.startsWith('June gives'), JSON.stringify(half))
  const note = await videoToolsets[0].pending!({ ...ctx, messageId: 'turn-1' } as ToolsetContext)
  assert(String(note).includes('rows 3 are not written') && String(note).includes('apply_script()'), String(note))
  const detail = await run('read_string', { rows: '2' })
  const rows = (detail.script as { rows: Record<string, unknown>[] }).rows
  assert(Array.isArray(rows[1]!.events) && rows[0]!.events === undefined && rows[2]!.written === false && String((detail.script as Record<string, unknown>).next).includes('write_rows(from=3'), JSON.stringify(rows).slice(0, 500))
  const whole = await run('write_rows', { from: 3, rows: [three] })
  assert(whole.ok === true && String(whole.note).includes('the script is whole') && unwrittenCount(state.view) === 0, JSON.stringify(whole))
  const laid = await run('apply_script', {})
  assert(laid.ok === true && JSON.stringify(laid.wrote) === '[3]' && laid.planned_not_written === undefined && state.view.session.rows[2]!.words.lines.length === 1 && String(laid.note).includes('Tell the user the story'), JSON.stringify(laid))
  assert(await videoToolsets[0].pending!({ ...ctx, messageId: 'turn-1' } as ToolsetContext) === null, 'whole and laid out: nothing pending')
  const after = testDocs.render('profiles/video-scratch', 'State', profileValues(state.view, [], LIMITS))
  assert(after.includes('3 rows, every one written · laid out on the rows'), after)
  const summary = await run('read_scratch', {})
  assert((summary.script as Record<string, unknown>).laid_out === true && String((summary.script as { rows: string[] }).rows[1]).includes('because The knock at the door'), JSON.stringify(summary.script))
  // without a script there is nothing to lay out or write, and the fixes name the writer and the plan
  state.view = { ...state.view, session: { ...state.view.session, script: null } }
  const none = await run('apply_script', {})
  assert(none.ok === false && String(none.fix).startsWith('write_script('), JSON.stringify(none))
  const unplanned = await run('write_rows', { from: 1, rows: [one] })
  assert(unplanned.ok === false && String(unplanned.fix).startsWith('plan_script('), JSON.stringify(unplanned))
})

const unwrittenCount = (view: ScratchView) => view.session.script?.rows.filter((row) => !row.keep && !row.written).length ?? -1

const NIGHT = [
  'June wipes the counter as the last customer leaves.', 'June flips the sign on the door to closed.', 'A knock rattles the glass and a soaked man waves.',
  'June shakes her head and points at the sign.', 'The man holds up an empty coffee tin and pleads.', 'June unlocks the door and lets him in.',
  'June scoops grounds into a paper bag for him.', 'He steps back into the rain with the bag held high.',
]

test('a plan short of the size the request asks goes back with it; a later turn that only continues keeps the concept and the size asked', async () => {
  const request = 'Make 8 videos: a coffee shop after closing, a soaked stranger knocks for one bag of grounds and she gives it to him free.'
  const first = toolkit(oneRow(), request)
  const short = await first.run('plan_script', { logline: 'June gives a stranger coffee after closing.', beats: NIGHT.slice(0, 3) })
  assert(short.ok === false && String((short.problems as string[])[0]).includes('the request says 8 videos, so it has 8 rows') && String(short.size_asked).startsWith('8 rows'), JSON.stringify(short))
  const planned = await first.run('plan_script', { logline: 'June gives a stranger coffee after closing.', beats: NIGHT })
  const script = first.state.view.session.script!
  assert(planned.ok === true && planned.rows === 8 && script.request === request && script.asked?.least === 8 && script.asked.why === 'the request says 8 videos', JSON.stringify(planned))
  // the next turn says only "continue": the concept and the size stay, and read_string gives the whole concept
  const next = toolkit(first.state.view, 'continue')
  const read = await next.run('read_string', {})
  assert(read.concept === request && read.this_request === 'continue' && String(read.size_asked).startsWith('8 rows: the request says 8 videos'), JSON.stringify(read).slice(0, 400))
  const again = await next.run('plan_script', { logline: 'June gives a stranger coffee after closing.', beats: NIGHT })
  const kept = next.state.view.session.script!
  assert(again.ok === true && kept.version === 2 && kept.request === request && kept.asked?.least === 8 && kept.asked.most === 8, JSON.stringify(kept.asked))
  // a request that changes the story is added to the concept, newest last
  const change = toolkit(next.state.view, 'Make him ruder when he knocks.')
  await change.run('plan_script', { logline: 'June gives a rude stranger coffee after closing.', beats: NIGHT })
  assert(change.state.view.session.script!.request === `${request}\n\nMake him ruder when he knocks.`, change.state.view.session.script!.request)
})
