import { test } from 'bun:test'
import { uuidv7 } from '../../../src/lib/ids.ts'
import { h3Clip } from '../../../src/lib/video/h3.ts'
import { renderH3Prompt } from '../../../src/lib/video/h3-prompt.ts'
import type { ScratchScript, ScratchSession, ScratchTake, ScriptRow } from '../../../src/plugins/video/scratch/contracts/types.ts'
import { applyChange } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { rowDraft } from '../../../src/plugins/video/scratch/domain/rows.ts'
import {
  askedRows, conceptOf, continueCall, layOutScript, nextWrite, planProblems, plannedRow, plannedRows, problemRow, rowsWords, scriptPending, scriptProblems, scriptRowWords, unwrittenRows, type StringRowFacts,
} from '../../../src/plugins/video/scratch/domain/script.ts'
import { upgradeSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { workLine } from '../../../src/plugins/video/scratch/domain/view.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const row = (over: Partial<ScriptRow> = {}): ScriptRow => ({ keep: false, written: true, beat: '', cause: '', opens: '', ends: '', inFrame: [], events: [], soundscape: '', music: '', ...over })
const CAST = [
  { id: 'S1', name: 'June', look: 'a woman in her thirties in a green apron', voice: 'a woman with a low warm voice' },
  { id: 'S2', name: 'Tom', look: 'a soaked man in a grey coat', voice: 'a hoarse man in his fifties' },
]
const ONE = row({
  beat: 'June counts the takings alone after closing.', cause: 'The shop has just closed for the night.',
  opens: 'June stands behind the counter of an empty coffee shop at night.', ends: 'June stands at the till with a stack of notes, looking at the door.', inFrame: ['June'],
  events: [{ kind: 'action', text: 'June counts banknotes into the till drawer, the coins clinking.' }, { kind: 'action', text: 'A knock rattles the glass door and June looks up.' }],
  soundscape: 'Rain on the window, the hum of the fridge, close clinks of coins.',
})
const TWO = row({
  beat: 'Tom asks for one bag of grounds and June lets him in.', cause: 'The knock at the door.',
  opens: 'June stands at the till looking at the door.', ends: 'Tom stands on the mat inside the door, dripping, June beside him.', inFrame: ['June', 'Tom'],
  events: [
    { kind: 'line', speaker: 'S2', action: 'leans to the glass', words: 'Only a bag of grounds, please.', language: 'English', voiceover: false },
    { kind: 'action', text: 'June crosses to the door and unlocks it, the bolt clacking.' },
    { kind: 'line', speaker: 'S1', action: 'pulls the door open', words: 'Come in out of the rain.', language: 'English', voiceover: false },
  ],
  soundscape: 'Rain hammering outside, the bell over the door jingling close.',
})
const script = (rows: ScriptRow[] = [ONE, TWO], over: Partial<ScratchScript> = {}): ScratchScript => ({
  version: 1, at: 1, request: 'a coffee shop after closing', asked: null, logline: 'After closing, June lets a soaked stranger in for one bag of coffee.', style: 'Cinematic, live-action, warm light',
  cast: CAST, rows, problems: [], appliedAt: null, ...over,
})
const facts = (count: number, withTakes: number[] = []): StringRowFacts[] => Array.from({ length: count }, (_, index) => ({ texts: [], beat: '', ends: '', takes: withTakes.includes(index + 1) }))
const checks = (string: StringRowFacts[] = facts(1)) => ({ seconds: 15.08, rowsMax: 40, string })
const has = (problems: string[], text: string) => problems.some((problem) => problem.includes(text))

test('a script row as H3 words: its opening first, actions in order, each line after the sentences before it, a cut starting a shot at its time', () => {
  const words = scriptRowWords(row({
    opens: 'June stands at the till', events: [
      { kind: 'line', speaker: 'S1', action: 'looks up', words: 'Closed.', language: '', voiceover: false },
      { kind: 'action', text: 'She walks to the door. She unlocks it' },
      { kind: 'cut', at: 6, text: 'a close-up of the bolt' },
      { kind: 'line', speaker: 'S2', action: '', words: 'Thanks.', language: 'French', voiceover: true },
    ], soundscape: ' Rain. ',
  }))
  assert(words.shots.map((shot) => `${shot.at}|${shot.text}`).join(' / ') === '0|June stands at the till. She walks to the door. She unlocks it. / 6|a close-up of the bolt.', JSON.stringify(words.shots))
  assert(words.lines.map((line) => `${line.speaker}:${line.shot}@${line.after}:${line.language}:${line.voiceover}`).join() === 'S1:1@1:English:false,S2:2@1:French:true', JSON.stringify(words.lines))
  assert(words.soundscape === 'Rain.' && words.music === '')
})

test('a script that moves the story on passes its checks', () => {
  const problems = scriptProblems(script(), checks())
  assert(problems.length === 0, problems.join('\n'))
})

test('the checks: rows the string needs, the cast, each row\'s spine, cuts, lines, who is seen, H3\'s warnings, a beat or an action told again', () => {
  assert(scriptProblems(script([]), checks()).join() === 'The script has no rows.')
  assert(has(scriptProblems(script(), checks(facts(3, [3]))), 'Rows 1 to 3 of the string have takes'), 'a row with takes is kept or rewritten')
  assert(has(scriptProblems(script([ONE, row({ keep: true })]), checks()), 'Row 2 keeps a row the string does not have'))
  const broken = scriptProblems(script([ONE, row({
    opens: 'June stands at the till.', inFrame: ['June'],
    events: [
      { kind: 'cut', at: 0.4, text: '' },
      { kind: 'action', text: 'June unlocks the door with a clack.' },
      { kind: 'line', speaker: 'S1', action: 'unlocks the door', words: 'Come in.', language: 'English', voiceover: false },
      { kind: 'line', speaker: 'S2', action: '', words: 'Thanks.', language: 'English', voiceover: false },
      { kind: 'line', speaker: 'S3', action: '', words: 'Hello.', language: 'English', voiceover: true },
      { kind: 'action', text: 'Tom says "Thank you so much" and steps in.' },
    ], music: 'No music.',
  })], { cast: [...CAST, { id: 'X9', name: '', look: '', voice: '' }] }), checks())
  for (const text of [
    '"X9" is not a voice id', 'X9 has no name', 'Row 2 has no beat', 'Row 2 has no cause', 'Row 2 has no ends', 'Row 2\'s cut at 0.4 s does not say what it cuts to', 'cuts go in order',
    'Row 2, line 1\'s action ("unlocks the door") is an action event again', 'Row 2, line 2: Tom speaks on screen but is not in in_frame', 'Row 2, line 3: S3 is not in the cast',
    'Row 2: Tom acts but is not in in_frame', 'Row 2: Shot 2 has spoken words in quotes', 'Row 2: The music says "No music"',
  ]) assert(has(broken, text), `${text}\n---\n${broken.join('\n')}`)
  // speech over the row's budget, as H3's own warning words it
  const long = Array.from({ length: 40 }, () => 'word').join(' ')
  assert(has(scriptProblems(script([row({ ...ONE, events: [...ONE.events, { kind: 'line', speaker: 'S1', action: '', words: long, language: 'English', voiceover: false }] })]), checks()), 'Row 1: The lines say 40 words'))
  // the same beat again, and a row that tells an earlier one again beside its new idea
  const again = scriptProblems(script([ONE, { ...TWO, beat: 'June counts the takings alone after closing time.' }]), checks())
  assert(has(again, 'Rows 1 and 2 have the same beat'), again.join('\n'))
  const retold = scriptProblems(script([ONE, { ...TWO, events: [{ kind: 'action', text: 'June counts banknotes into the till drawer as Tom knocks again.' }, ...TWO.events] }]), checks())
  assert(has(retold, 'Row 2 tells row 1 again: "June counts banknotes'), retold.join('\n'))
})

/** A session of `count` empty rows with the script on it. */
function stringOf(count: number, on: ScratchScript): ScratchSession {
  let session = newSession({ id: uuidv7(), name: 'S', mode: 'quality', now: 1 })
  for (let index = 1; index < count; index++) session = applyChange(session, { kind: 'addRow' })
  session = applyChange(session, { kind: 'length', seconds: 15 })
  return { ...session, script: on }
}
const takeOn = (rowId: string) => ({ id: uuidv7(), rowId, state: 'ready' }) as ScratchTake

test('laying out: the cast, each row\'s words with its lines inside their shots, its beat and ends; rows added and removed to fit; a second time changes nothing', () => {
  const { session, layout } = layOutScript(stringOf(3, script()), [], 5)
  assert(session.rows.length === 2 && layout.removed === 1 && layout.wrote.join() === '1,2' && layout.added.length === 0 && session.script!.appliedAt === 5, JSON.stringify(layout))
  assert(session.cast.map((speaker) => `${speaker.id} ${speaker.name}`).join() === 'S1 June,S2 Tom' && layout.cast.join() === 'S1 June,S2 Tom')
  const [one, two] = session.rows
  assert(one!.words.style === 'Cinematic, live-action, warm light' && two!.words.style === '' && two!.beat.startsWith('Tom asks') && two!.ends.startsWith('Tom stands'), JSON.stringify(two))
  assert(two!.words.lines.map((line) => `${line.speaker}@${line.after}`).join() === 'S2@1,S1@2', JSON.stringify(two!.words.lines))
  const prompt = renderH3Prompt(h3Clip('frames', 15, { width: 1344, height: 768 }), rowDraft(session, two!, []).words)
  assert(prompt.includes('[Shot 1] Cinematic, live-action, warm light. June stands at the till looking at the door. Tom (S2), a hoarse man in his fifties, leans to the glass and says: <d>[English] Only a bag of grounds, please.</d> June crosses to the door and unlocks it, the bolt clacking. June (S1), a woman with a low warm voice, pulls the door open and says: <d>[English] Come in out of the rain.</d>'), prompt)
  const again = layOutScript(session, [], 6)
  assert(again.layout.wrote.length === 0 && again.layout.added.length === 0 && again.layout.removed === 0, JSON.stringify(again.layout))
  // a longer script adds the rows it needs
  const longer = layOutScript({ ...session, script: script([ONE, TWO, row({ ...TWO, beat: 'June hands Tom the bag for free.' })]) }, [], 7)
  assert(longer.session.rows.length === 3 && longer.layout.added.join() === '3' && longer.layout.wrote.join() === '3', JSON.stringify(longer.layout))
})

test('laying out: a kept row stays as it is, rows past the script that have takes stay, rows written over takes are named', () => {
  let session = stringOf(3, script([row({ keep: true, beat: 'A kite flies over the sea.' }), TWO]))
  const [first, second, third] = session.rows
  session = applyChange(session, { kind: 'row', rowId: first!.id, row: { words: { shots: [{ id: 'k', at: 0, text: 'A kite over the sea.' }] } } })
  const { session: laid, layout } = layOutScript(session, [takeOn(first!.id), takeOn(second!.id), takeOn(third!.id)], 9)
  assert(layout.kept.join() === '1' && layout.wrote.join() === '2' && layout.renderAgain.join() === '2' && layout.left.join() === '3' && layout.removed === 0, JSON.stringify(layout))
  assert(laid.rows.length === 3 && laid.rows[0]!.words.shots[0]!.text === 'A kite over the sea.' && laid.rows[0]!.beat === 'A kite flies over the sea.', 'a kept row keeps its words; its empty beat is written')
  assert(laid.rows[2]!.id === third!.id, 'the row past the script with takes stays')
})

test('no script, nothing to lay out', () => {
  let threw = ''
  try { layOutScript({ ...stringOf(1, script()), script: null }, [], 1) } catch (error) { threw = String(error) }
  assert(threw.includes('write_script'), threw)
})

// ---- the plan, then the rows

const beats = (count: number) => Array.from({ length: count }, (_, index) => `Moment ${index + 1}: June ${['opens', 'sweeps', 'locks', 'counts', 'hears', 'answers', 'unbolts', 'pours', 'wraps', 'hands'][index % 10]} the ${['shutters', 'floor', 'till', 'notes', 'knock', 'door', 'bolt', 'grounds', 'bag', 'parcel'][Math.floor(index / 10) % 10]}.`)

test('the size asked is read from the request: videos, a running time, more on top of what the string tells, a ceiling; a request that states none keeps the one before, else the concept\'s', () => {
  const read = (request: string, over: Partial<Parameters<typeof askedRows>[0]> = {}) => askedRows({ request, concept: request, rowSeconds: 15, telling: 0, before: null, ...over })
  const forty = read('Make 40 videos of a coffee shop night shift')!
  assert(forty.least === 40 && forty.most === 40 && forty.why === 'the request says 40 videos', JSON.stringify(forty))
  const minutes = read('A 3 minute film about a lighthouse keeper')!
  assert(minutes.least === 13 && minutes.most === 15 && minutes.why.includes('3 minutes') && minutes.why.includes('15 s a row'), JSON.stringify(minutes))
  const more = read('Add 5 more rows where she walks home', { telling: 12 })!
  assert(more.least === 17 && more.most === 17 && more.why.includes('5 more'), JSON.stringify(more))
  const most = read('Up to 10 clips, a cat chasing a laser')!
  assert(most.least === 1 && most.most === 10, JSON.stringify(most))
  assert(read('A cat surfing a wave at sunset') === null, 'nothing stated: the Writer decides')
  // a later turn that states none keeps the size the script was held to; with none before, the concept's
  assert(read('continue', { concept: 'continue', before: forty }) === forty)
  assert(read('continue', { concept: 'Make 40 videos of a night shift\n\ncontinue' })!.least === 40)
  // words to be said never count
  assert(read('She says "give me 3 videos" and laughs') === null)
})

test('the concept: the request that started the plan, whole; a turn that carries on leaves it, one that says more is added newest last', () => {
  const start = 'A coffee shop after closing. '.repeat(120).trim()
  assert(start.length > 2000 && conceptOf(null, start, 48000, false) === start, 'longer than 2,000 characters, kept whole')
  for (const request of ['continue', 'Continue the script: write rows 13 to 40.', 'ok, carry on', 'write the rest', 'go on please']) assert(conceptOf(start, request, 48000, false) === start, request)
  assert(conceptOf(start, 'anything at all', 48000, true) === start, 'Auto\'s requests carry on')
  const changed = conceptOf('A coffee shop after closing.', 'Make him ruder in the middle.', 48000, false)
  assert(changed === 'A coffee shop after closing.\n\nMake him ruder in the middle.', changed)
  const capped = conceptOf('a'.repeat(60), 'b'.repeat(60), 101, false)
  assert(capped.length <= 101 && capped.startsWith('aaa') && capped.endsWith('bbb'), capped)
})

test('a plan: short of the size asked, over the most rows, a beat that is not a sentence or comes twice, a kept row the string lacks, the cast', () => {
  const asked = { least: 40, most: 40, why: 'the request says 40 videos' }
  const short = planProblems({ beats: beats(5), keep: [], cast: CAST }, { rowsMax: 120, string: facts(0), asked })
  assert(short.length === 1 && short[0]!.startsWith('The plan has 5 rows; the request says 40 videos, so it has 40 rows.'), short.join('\n'))
  assert(planProblems({ beats: beats(40), keep: [], cast: CAST }, { rowsMax: 120, string: facts(0), asked }).length === 0, 'forty beats pass')
  const ranged = planProblems({ beats: beats(20), keep: [], cast: CAST }, { rowsMax: 120, string: facts(0), asked: { least: 14, most: 16, why: 'x' } })
  assert(has(ranged, 'so it has at most 16 rows'), ranged.join('\n'))
  assert(has(planProblems({ beats: beats(41), keep: [], cast: CAST }, { rowsMax: 40, string: facts(0), asked: null }), 'a string holds at most 40'))
  const bad = planProblems({ beats: ['June counts the takings alone after closing.', 'Tom knocks.x', '', 'June counts the takings alone after closing time.'], keep: [6], cast: [...CAST, { id: 'S1', name: 'Ann', look: '', voice: 'v' }] }, { rowsMax: 40, string: facts(0, []), asked: null })
  for (const text of ['Row 2\'s beat ("Tom knocks.x") is not a sentence', 'Row 3 has no beat', 'Rows 1 and 4 have the same beat', 'keep names row 6', 'S1 is in the cast twice']) assert(has(bad, text), `${text}\n${bad.join('\n')}`)
  assert(has(planProblems({ beats: beats(2), keep: [], cast: [] }, { rowsMax: 40, string: facts(3, [3]), asked: null }), 'Rows 1 to 3 of the string have takes'))
  // a kept row's beat is the string's own
  assert(planProblems({ beats: ['', ...beats(2).slice(1)], keep: [1], cast: [] }, { rowsMax: 40, string: [{ texts: [], beat: 'A kite over the sea.', ends: '', takes: true }], asked: null }).length === 0)
})

test('a plan\'s rows: planned with their beat, kept rows as the string has them, and a beat unchanged keeps what was written for it', () => {
  const before = [ONE, TWO]
  const rows = plannedRows(before, { beats: ['A kite.', 'A new first beat for June.', TWO.beat, ONE.beat], keep: [1] }, [{ texts: [], beat: 'A kite over the sea.', ends: 'The kite lands.', takes: true }])
  assert(rows[0]!.keep && rows[0]!.written && rows[0]!.beat === 'A kite over the sea.' && rows[0]!.ends === 'The kite lands.', JSON.stringify(rows[0]))
  assert(!rows[1]!.written && rows[1]!.beat === 'A new first beat for June.' && rows[1]!.events.length === 0)
  assert(rows[2]!.written && rows[2]!.events.length === 3 && rows[3]!.written && rows[3]!.opens === ONE.opens, 'written rows move with their beat')
  assert(unwrittenRows({ rows }).join() === '2' && rowsWords([2, 3, 4, 9, 11, 12]) === '2 to 4, 9 and 11 to 12' && rowsWords([7]) === '7')
  const next = nextWrite({ rows: [ONE, ...Array.from({ length: 39 }, (_, at) => plannedRow(`Beat ${at + 2} happens.`))] }, 6)!
  assert(next.from === 2 && next.to === 7 && next.call === 'write_rows(from=2, rows=[...])', JSON.stringify(next))
  assert(nextWrite({ rows: [ONE, TWO] }, 6) === null && continueCall({ rows: [ONE, plannedRow('x'), plannedRow('y')] }) === 'write_script(task="Continue the script: write rows 2 to 3.", wait=true)')
})

test('checks on a part: only the rows of the batch, every earlier row read; planned rows are not checked', () => {
  const planned = script([ONE, plannedRow('Tom asks for one bag of grounds and June lets him in.'), plannedRow('June hands Tom the bag for free.')])
  assert(scriptProblems(planned, checks()).length === 0, 'unwritten rows are not checked')
  const told = script([ONE, { ...TWO, events: [{ kind: 'action', text: 'June counts banknotes into the till drawer as Tom knocks again.' }, ...TWO.events] }, plannedRow('June hands Tom the bag for free.')])
  assert(has(scriptProblems(told, checks(), { from: 2, to: 2 }), 'Row 2 tells row 1 again'), 'row 1 is read for row 2')
  const broken = script([row({ beat: 'x' }), TWO], { cast: [{ id: 'X9', name: '', look: '', voice: '' }] })
  const part = scriptProblems(broken, checks(), { from: 2, to: 2 })
  assert(!part.some((problem) => problem.startsWith('Row 1') || problem.includes('X9')), part.join('\n'))
  assert(problemRow('Row 12, line 2: Tom speaks') === 12 && problemRow('Rows 3 and 9 have the same beat') === 9 && problemRow('"X9" is not a voice id') === null)
})

test('laying out a plan: written rows get their words, planned rows their beat only (rows added for them), and a beat that changed loses its old ending', () => {
  const plan = script([ONE, plannedRow('Tom asks for one bag of grounds and June lets him in.'), plannedRow('June hands Tom the bag for free.')])
  let session = stringOf(2, plan)
  session = applyChange(session, { kind: 'row', rowId: session.rows[1]!.id, row: { beat: 'An old beat.', ends: 'An old ending.' } })
  const { session: laid, layout } = layOutScript(session, [], 3)
  assert(laid.rows.length === 3 && layout.wrote.join() === '1' && layout.planned.join() === '2,3' && layout.added.join() === '3', JSON.stringify(layout))
  assert(laid.rows[1]!.beat.startsWith('Tom asks') && laid.rows[1]!.ends === '' && laid.rows[2]!.beat === 'June hands Tom the bag for free.' && !laid.rows[2]!.words.shots.some((shot) => shot.text.trim()), JSON.stringify(laid.rows[2]))
})

test('the pending note: rows planned and not written go back with the exact call; a whole script not laid out is laid out; nothing when the turn did not work on it', () => {
  const plan = script([ONE, plannedRow('Tom asks.'), plannedRow('June hands it over.')])
  const note = scriptPending(plan, true)!
  assert(note.includes('rows 2 to 3 are not written') && note.includes('write_script(task="Continue the script: write rows 2 to 3.", wait=true)') && note.includes('apply_script()'), note)
  assert(scriptPending(plan, false) === null && scriptPending(null, true) === null)
  assert(scriptPending(script(), true)!.includes('apply_script()') && scriptPending(script(undefined, { appliedAt: 4 }), true) === null)
})

test('a stored script from before plans reads as written, with no size asked', () => {
  const old = { ...script(), rows: script().rows.map(({ written: _written, ...rest }) => rest) } as unknown as ScratchScript
  delete (old as { asked?: unknown }).asked
  const session = upgradeSession({ ...stringOf(1, script()), script: old }, 'quality')
  assert(session.script!.asked === null && session.script!.rows.every((item) => item.written), JSON.stringify(session.script!.rows[0]))
})

test('what works now, in words with numbers', () => {
  const plan = script([ONE, ...Array.from({ length: 39 }, (_, at) => plannedRow(`Beat ${at + 2}.`))])
  const session = stringOf(10, plan)
  const take = (rowId: string, state: ScratchTake['state']) => ({ ...takeOn(rowId), state }) as ScratchTake
  assert(workLine({ session, takes: [], media: [], auto: false, bit: false }) === null)
  assert(workLine({ session, takes: [], media: [], auto: false, bit: true }) === 'Writing the script: 1 of 40 rows')
  const line = workLine({ session, takes: [take(session.rows[6]!.id, 'running'), take(session.rows[7]!.id, 'queued')], media: [], auto: true, bit: false })
  assert(line === 'Auto: rendering row 7 of 10, 1 more queued', String(line))
  assert(workLine({ session: { ...session, script: null }, takes: [], media: [], auto: true, bit: true }) === 'Bit is working · Auto is on')
})

test('scenes and shots asked of a string are a least number of rows, videos the exact number', () => {
  const read = (request: string) => askedRows({ request, concept: request, rowSeconds: 15, telling: 0, before: null })
  const scenes = read('Tell it in 6 scenes')!
  assert(scenes.least === 6 && scenes.most > 1000 && scenes.why === 'the request says 6 scenes', JSON.stringify(scenes))
  const shots = read('Lay it out as 12 shots')!
  assert(shots.least === 12 && shots.most > 1000, JSON.stringify(shots))
  // a plan with more rows than the scenes asked is no problem; one with fewer is sent back as "at least"
  assert(planProblems({ beats: beats(9), keep: [], cast: CAST }, { rowsMax: 120, string: [], asked: scenes }).length === 0)
  const few = planProblems({ beats: beats(4), keep: [], cast: CAST }, { rowsMax: 120, string: [], asked: scenes })
  assert(few.length === 1 && few[0]!.includes('at least 6 rows'), JSON.stringify(few))
  // videos stay exact, and a number inside the story or a rate states no size
  const videos = read('Make 8 videos of the heist')!
  assert(videos.least === 8 && videos.most === 8)
  assert(read('She films 10 videos of her cat') === null && read('Go on, one row per turn') === null)
})
