import { readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { diffScratch, type ScratchBeat, type ScratchStaged } from '../../../src/plugins/video/scratch/client/bit/diff.ts'
import { QUESTIONS, questionFor, topicOf } from '../../../src/plugins/video/scratch/client/bit/lock.ts'
import { SCRATCH_TOOLS } from '../../../src/plugins/video/scratch/contracts/targets.ts'
import { Stage } from '../../../src/components/bit/stage.ts'
import type { Probe } from '../../../src/components/bit/guard.ts'
import type { ToolEntry } from '../../../src/components/bit/choreography.ts'
import type { H3Words } from '../../../src/lib/video/types.ts'
import type { MediaItem, ScratchRow, ScratchSession, ScratchTake, ScratchVideo } from '../../../src/plugins/video/scratch/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (a: unknown, b: unknown, message = 'Values differ') => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`)

const words = (over: Partial<H3Words> = {}): H3Words => ({ style: '', shots: [{ id: 's1', at: 0, text: '' }], speakers: [], lines: [], soundscape: '', music: '', summary: '', embeddings: [], raw: null, ...over })
const row = (id: string, over: Partial<ScratchRow> = {}): ScratchRow => ({ id, words: words(), first: null, carryAudio: true, seconds: 5, seed: null, chosenTakeId: null, ...over })
const video = (over: Partial<ScratchVideo> = {}): ScratchVideo => ({
  mode: 'quality', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [],
  aspect: '16:9', size: { width: 1344, height: 768 }, seconds: 5, seed: null, variations: 1, checkpoints: { frames: null, references: null }, ...over,
})
const session = (over: { video?: ScratchVideo; rows?: ScratchRow[]; name?: string } = {}): ScratchSession => ({
  id: 'v1', name: over.name ?? 'Test', createdAt: 1, updatedAt: 1, revision: 1, video: over.video ?? video(),
  pictures: { engine: 'krea2', model: null, loras: [], steps: null }, edits: { engine: 'qwen-image', model: null, loras: [], steps: null }, music: { model: null, steps: null, cfg: null },
  draft: { parts: { first: null, last: null, guides: [], continueFrom: null, audioAt: null, pictures: [], videos: [], audios: [], control: null }, words: words() },
  rows: over.rows ?? [row('r1')], selectedTakeId: null, overrides: {}, rules: [],
})
const media = (id: string, over: Partial<MediaItem> = {}): MediaItem => ({
  id, kind: 'picture', label: id, state: 'ready', file: { ext: 'png', type: 'image/png', bytes: 1, width: 8, height: 8, seconds: null, audio: null },
  origin: { by: 'upload', filename: null }, createdAt: 1, error: null, ...over,
})
const running = (id: string, over: Partial<MediaItem> = {}) => media(id, { state: 'running', file: null, origin: { by: 'generate', prompt: 'x', engine: 'krea2', model: null, loras: [], steps: null, seed: 1, pose: null }, ...over })
const take = (id: string, number: number, over: Partial<ScratchTake> = {}): ScratchTake => ({
  id, rowId: 'r1', number, createdAt: number, state: 'queued', error: null,
  clip: { task: 'frames', seconds: 5, width: 1344, height: 768, first: null, last: null, guides: [], continueFrom: null, audioAt: null, pictures: [], videos: [], audios: [], control: null },
  words: words(), prompt: '', tuning: { mode: 'quality', quality: 'draft', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [], seed: 1, checkpoint: null },
  frames: 121, recipe: null, timings: { queuedAt: number, startedAt: null, finishedAt: null }, seconds: null, kept: false, judgement: null, files: { poster: false, last: false, sheet: false }, ...over,
})
const view = (over: Partial<ScratchStaged> = {}): ScratchStaged => ({ session: session(), media: [], takes: [], ...over })
const withRows = (rows: ScratchRow[], rest: Partial<ScratchStaged> = {}): ScratchStaged => view({ session: session({ rows }), ...rest })
/** The beats Bit acts out (syncs only land). */
const kinds = (beats: ScratchBeat[]) => beats.filter((beat) => beat.kind !== 'sync').map((beat) => beat.kind)
/** Every beat landed in order, as Bit performs them. */
const landed = (shown: ScratchStaged, beats: ScratchBeat[]) => beats.reduce((next, beat) => beat.commit(next), shown)
const only = <K extends ScratchBeat['kind']>(beats: ScratchBeat[], kind: K) => beats.filter((beat): beat is Extract<ScratchBeat, { kind: K }> => beat.kind === kind)

test('rows: a row joins empty, its words are written, its picture put on and its length set; a removal is tossed', () => {
  const a = withRows([row('r1')])
  const b = withRows([row('r1'), row('r2', { words: words({ style: 'Cinematic', shots: [{ id: 's1', at: 0, text: 'She walks.' }] }), seconds: 8, first: null, carryAudio: false })])
  const beats = diffScratch(a, b)
  same(kinds(beats), ['row-added', 'words', 'words', 'row-setup'])
  assert(beats[0].commit(a).session.rows.length === 2 && beats[0].commit(a).session.rows[1].words.style === '')
  const end = landed(a, beats)
  assert(end.session.rows[1].words.style === 'Cinematic' && end.session.rows[1].seconds === 8)
  const picture = withRows([row('r1', { first: 'm1' }), row('r2')], { media: [media('m1')] })
  const first = diffScratch(withRows([row('r1'), row('r2')]), picture)
  same(kinds(first), ['first'])
  assert(only(first, 'first')[0].row === 'r1' && landed(withRows([row('r1'), row('r2')]), first).media.length === 1)
  const gone = diffScratch(b, a)
  same(kinds(gone), ['row-removed'])
  assert(landed(b, gone).session.rows.length === 1)
  const moved = diffScratch(withRows([row('r1'), row('r2')]), withRows([row('r2'), row('r1')]))
  same(kinds(moved), [])
  same(landed(withRows([row('r1'), row('r2')]), moved).session.rows.map((item) => item.id), ['r2', 'r1'])
})

test('words: each field, shot, line and the raw prompt of a row is written; sound is marked for the headphones', () => {
  const a = withRows([row('r1')])
  const written = withRows([row('r1', { words: words({
    style: 'Cinematic', soundscape: 'Rain', music: 'Piano', embeddings: ['x'], speakers: [{ id: 'S1', voice: 'low' }],
    shots: [{ id: 's1', at: 0, text: 'One' }, { id: 's2', at: 2, text: 'Two' }], lines: [{ id: 'l1', speaker: 'S1', language: 'English', words: 'Hi', shot: 1, voiceover: false }], raw: 'by hand',
  }) })])
  const beats = diffScratch(a, written)
  same(kinds(beats), ['words', 'words', 'words', 'words', 'words', 'words', 'words', 'lines', 'raw'])
  assert(only(beats, 'words').filter((beat) => beat.sound).length === 3 && only(beats, 'words')[0].target === 'row-field:r1:style')
  same(landed(a, beats).session.rows, written.session.rows)
  assert(only(beats, 'words').some((beat) => beat.part === 'shot+' && beat.target === 'row-shot:r1:2'))
})

test('takes: queued, running (no beat), ready, failed; one first seen finished plays queued and ready', () => {
  const a = withRows([row('r1')])
  const queued = take('t1', 1)
  const b = withRows([row('r1')], { takes: [queued] })
  const clap = diffScratch(a, b)
  same(kinds(clap), ['take-queued'])
  assert(clap[0].commit(a).takes[0].state === 'queued' && only(clap, 'take-queued')[0].row === 'r1')
  const run = { ...queued, state: 'running' as const, timings: { ...queued.timings, startedAt: 5 } }
  const started = diffScratch(b, withRows([row('r1')], { takes: [run] }))
  same(kinds(started), [], 'a take starting to run is ambient work')
  const ready = { ...run, state: 'ready' as const, seconds: 5 }
  same(kinds(diffScratch(withRows([row('r1')], { takes: [run] }), withRows([row('r1')], { takes: [ready] }))), ['take-ready'])
  same(kinds(diffScratch(a, withRows([row('r1')], { takes: [ready] }))), ['take-queued', 'take-ready'])
  same(kinds(diffScratch(b, withRows([row('r1')], { takes: [take('t1', 1, { state: 'failed', error: 'boom' })] }))), ['take-failed'])
})

test('takes: variations are queued together, a deleted one is tossed, a newest-first order is kept', () => {
  const a = withRows([row('r1')], { takes: [take('t1', 1)] })
  const b = withRows([row('r1')], { takes: [take('t3', 3), take('t2', 2), take('t1', 1)] })
  const beats = diffScratch(a, b)
  same(only(beats, 'take-queued').map((beat) => beat.number), [2, 3])
  same(landed(a, beats).takes.map((item) => item.id), ['t3', 't2', 't1'])
  const gone = diffScratch(b, a)
  same(kinds(gone), ['take-deleted', 'take-deleted'])
  same(landed(b, gone).takes.map((item) => item.id), ['t1'])
})

test('chosen: a row settling on a take is cheered after the take lands', () => {
  const ready = take('t1', 1, { state: 'ready', seconds: 5 })
  const a = withRows([row('r1')])
  const b = withRows([row('r1', { chosenTakeId: 't1' })], { takes: [ready] })
  const beats = diffScratch(a, b)
  same(kinds(beats), ['take-queued', 'take-ready', 'chosen'])
  assert(landed(a, beats).session.rows[0].chosenTakeId === 't1')
  const renamed = diffScratch(a, view({ session: session({ name: 'June, walking' }) }))
  same(kinds(renamed), [])
  assert(landed(a, renamed).session.name === 'June, walking')
})

test('stitch: the stitched video appears while it is made, is ready, or fails; other media just land', () => {
  const stitching = (over: Partial<MediaItem> = {}) => media('s1', { kind: 'video', origin: { by: 'stitch', takes: ['t1'] }, ...over })
  const a = view()
  const b = view({ media: [stitching({ state: 'running', file: null })] })
  same(kinds(diffScratch(a, b)), ['stitch-started'])
  same(kinds(diffScratch(b, view({ media: [stitching()] }))), ['stitched'])
  same(kinds(diffScratch(b, view({ media: [stitching({ state: 'failed', file: null, error: 'boom' })] }))), ['stitch-failed'])
  const plain = diffScratch(a, view({ media: [media('m1')] }))
  same(kinds(plain), [])
  assert(landed(a, plain).media.length === 1)
})

test('stage: the session lands beat by beat, and with every beat landed the view is the live session itself', () => {
  const clock = { at: 0 }
  const a = withRows([row('r1')])
  const stage = new Stage(a, diffScratch, () => ({ maxLagMs: 4000, queueMax: 40 }), () => clock.at)
  const live = withRows([row('r1', { words: words({ style: 'Cinematic' }) }), row('r2')], { takes: [take('t1', 1)] })
  stage.update(live, 'agent')
  same(kinds(stage.pending), ['words', 'row-added', 'take-queued'])
  assert(stage.shown.session.rows.length === 1, 'nothing shows yet')
  stage.commit(stage.pending[0])
  assert(stage.shown.session.rows.length === 1 && stage.shown.session.rows[0].words.style === 'Cinematic', 'row 1 is written first, in row order')
  stage.commit(stage.pending[0])
  assert(stage.shown.session.rows.length === 2, 'then the new row joins')
  while (stage.pending.length) stage.commit(stage.pending[0])
  assert(stage.shown === stage.target, 'the live session itself')
})

test('lock: the question follows what was touched and what Bit is rendering', () => {
  const probe = (id: string | null): Probe => ({
    closest: (selector: string) => selector === '[data-scratch]' && id ? { closest: () => null, getAttribute: () => id, textContent: null } : null,
    getAttribute: () => null, textContent: null,
  })
  const topics: [string, string][] = [
    ['header', 'setup'], ['mode', 'setup'], ['config', 'setup'], ['rows', 'rows'], ['row:r1', 'rows'], ['row-first:r1', 'rows'], ['row-carry:r1', 'rows'], ['add-row', 'rows'],
    ['row-prompt:r1', 'words'], ['row-field:r1:style', 'words'], ['row-shot:r1:1', 'words'], ['row-sent:r1', 'words'], ['row-render:r1', 'render'],
    ['row-takes:r1', 'takes'], ['row-player:r1', 'takes'], ['take:t1', 'takes'], ['run:t1', 'takes'], ['stitch', 'stitch'], ['timeline', 'timeline'], ['segment:r1', 'timeline'], ['mystery', 'fallback'],
  ]
  for (const [id, topic] of topics) assert(topicOf(probe(id)) === topic, `${id} is about ${topic}`)
  assert(topicOf(null) === 'fallback' && topicOf(probe('take:t1'), 'r') === 'fallback', 'keys have no topic of their own')
  const call = (name: string, input: unknown = {}, runningNow = true): ToolEntry => ({ id: name, name, input, output: null, running: runningNow })
  const idle = { task: false, calls: [] }
  for (const topic of Object.keys(QUESTIONS)) assert(questionFor(topic, idle) === QUESTIONS[topic as keyof typeof QUESTIONS], `${topic} has its question`)
  assert(questionFor('something else', idle) === QUESTIONS.fallback)
  assert(questionFor('takes', { task: false, calls: [call('render_row')] }) === 'Bit is rendering a take — stop him and take over?')
  assert(questionFor('takes', { task: false, calls: [call('wait', { take: 3 })] }) === 'Bit is rendering take 3 — stop him and take over?')
  assert(questionFor('words', { task: false, calls: [call('render_row')] }) === QUESTIONS.words, 'what is touched decides when it is not about the take')
  assert(questionFor('takes', { task: false, calls: [call('render_row', {}, false)] }) === QUESTIONS.takes, 'a finished call asks nothing')
})

test('acts: every tool of the scratch toolset has an act in the adapter', async () => {
  const source = await readFile(new URL('../../../src/plugins/video/scratch/client/bit/adapter.ts', import.meta.url), 'utf8')
  for (const name of SCRATCH_TOOLS) assert(new RegExp(`^  ${name}: \\{`, 'm').test(source), `${name} has an act`)
})
