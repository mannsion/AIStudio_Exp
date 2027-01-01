import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../../support/settings.ts'
import { createDiskFileStore } from '../../../src/server/storage/file-store.ts'
import { defaultImageRunDeps } from '../../../src/server/image-runs/runner.ts'
import { createScratchStore } from '../../../src/plugins/video/scratch/server/store.ts'
import { createScratchJobs } from '../../../src/plugins/video/scratch/server/jobs.ts'
import { applyChange, snapSeconds } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { newSession, upgradeSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { CONTINUE_FRAMES, chosenTake, rowDraft, rowProblems, rowSpeakers, stitchPlan } from '../../../src/plugins/video/scratch/domain/rows.ts'
import { uuidv7 } from '../../../src/lib/ids.ts'
import type { ScratchSession, ScratchTake } from '../../../src/plugins/video/scratch/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function rejects(operation: () => unknown, match: string) {
  try { operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to throw')
}
async function rejectsAsync(operation: () => Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to reject')
}

const fresh = () => newSession({ id: uuidv7(), name: 'S', mode: 'quality', now: 1 })
/** A session with `count` rows, the first holding some words. */
function stringOf(count: number): ScratchSession {
  let session = fresh()
  for (let index = 1; index < count; index++) session = applyChange(session, { kind: 'addRow' })
  return session
}
const takeOf = (id: string, rowId: string | null, over: Partial<ScratchTake> = {}): ScratchTake => ({
  id, rowId, number: 1, createdAt: 1, state: 'ready', error: null, seconds: 5.17, frames: 124, kept: false, judgement: null, recipe: null,
  clip: { task: 'frames', first: null, last: null, guides: [], continueFrom: null, audioAt: null, pictures: [], videos: [], audios: [], control: null, seconds: 5.17, width: 1344, height: 768 },
  words: fresh().draft.words, prompt: 'p', tuning: { mode: 'quality', quality: 'final', steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [], seed: 1, checkpoint: null },
  timings: { queuedAt: 1, startedAt: 1, finishedAt: 2 }, files: { poster: false, last: false, sheet: false }, ...over,
} as ScratchTake)

test('a new session has one row; an older one gets a row from its draft, the same on every read', () => {
  const session = fresh()
  assert(session.rows.length === 1 && session.rows[0]!.first === null && session.rows[0]!.carryAudio && session.rows[0]!.seconds === session.video.seconds && session.rows[0]!.chosenTakeId === null)
  const old = { ...fresh(), draft: { ...fresh().draft, parts: { ...fresh().draft.parts, first: 'pic' } } } as Partial<ScratchSession> & { id: string }
  delete old.rows
  const a = upgradeSession(old, 'quality')
  const b = upgradeSession(old, 'quality')
  assert(a.rows.length === 1 && a.rows[0]!.first === 'pic' && a.rows[0]!.id === old.id && a.rows[0]!.id === b.rows[0]!.id)
  // a row from disk missing fields gets the starting values
  const partial = upgradeSession({ ...fresh(), rows: [{ id: 'r' } as never] }, 'quality')
  assert(partial.rows[0]!.words.shots.length === 1 && partial.rows[0]!.carryAudio && partial.rows[0]!.seed === null)
})

test('rows: add, patch, move and remove', () => {
  let session = fresh()
  const first = session.rows[0]!.id
  session = applyChange(session, { kind: 'addRow', words: { style: 'noir' } })
  const second = session.rows[1]!
  assert(second.words.style === 'noir' && second.words.shots.length === 1 && second.seconds === session.video.seconds)
  session = applyChange(session, { kind: 'addRow', after: first })
  assert(session.rows[1]!.id !== second.id && session.rows[2]!.id === second.id)
  session = applyChange(session, { kind: 'row', rowId: first, row: { first: 'pic', seed: 5, carryAudio: false, words: { shots: [] } } })
  const patched = session.rows[0]!
  assert(patched.first === 'pic' && patched.seed === 5 && !patched.carryAudio && patched.words.shots.length === 1)
  // a row has no length of its own: the string's one length is set for every row at once
  rejects(() => applyChange(session, { kind: 'row', rowId: first, row: { seconds: 8 } }), 'string\'s length')
  session = applyChange(session, { kind: 'length', seconds: 99 })
  assert(session.video.seconds === snapSeconds(15) && session.rows.every((row) => row.seconds === snapSeconds(15)), 'every row and new rows run the string\'s length, on the grid')
  // the length changes at any time; every row's cuts keep their places in proportion
  const cut = session.rows[0]!.id
  session = applyChange(session, { kind: 'row', rowId: cut, row: { words: { shots: [{ id: 's1', at: 0, text: 'wide' }, { id: 's2', at: 7.5, text: 'close' }] } } })
  const half = snapSeconds(7.5)
  session = applyChange(session, { kind: 'length', seconds: 7.5 })
  const shots = session.rows.find((item) => item.id === cut)!.words.shots
  assert(session.rows.every((row) => row.seconds === half) && shots[0]!.at === 0 && Math.abs(shots[1]!.at - (7.5 * half) / snapSeconds(15)) < 0.01, 'a shorter string moves every row\'s cuts in proportion')
  session = applyChange(session, { kind: 'video', video: { seconds: 15 } })
  assert(session.rows.every((row) => row.seconds === snapSeconds(15)), 'a length set with the video settings reaches every row too')
  rejects(() => applyChange(session, { kind: 'length', seconds: Number.NaN }), 'number')
  rejects(() => applyChange(session, { kind: 'row', rowId: second.id, row: { first: 'pic' } }), 'first row')
  rejects(() => applyChange(session, { kind: 'row', rowId: first, row: { seed: 1.5 } }), 'whole number')
  rejects(() => applyChange(session, { kind: 'row', rowId: 'nope', row: {} }), 'no such row')
  session = applyChange(session, { kind: 'moveRow', rowId: second.id, to: 0 })
  assert(session.rows[0]!.id === second.id && session.rows[1]!.first === null, 'a row moved below the first no longer opens on a picture')
  session = applyChange(session, { kind: 'removeRow', rowId: second.id })
  assert(session.rows.length === 2)
  session = applyChange(session, { kind: 'removeRow', rowId: session.rows[0]!.id })
  const only = session.rows[0]!
  session = applyChange(session, { kind: 'removeRow', rowId: only.id })
  assert(session.rows.length === 1 && session.rows[0]!.id !== only.id && session.rows[0]!.first === null && session.rows[0]!.seconds === session.video.seconds, 'deleting the only row leaves a new empty row in its place')
})

test('a row draft: row 1 opens on its picture, a later row continues the chosen take above with or without its sound', () => {
  let session = stringOf(2)
  const [one, two] = session.rows
  session = applyChange(session, { kind: 'row', rowId: one!.id, row: { first: 'pic' } })
  const t1 = takeOf(uuidv7(), one!.id)
  assert(rowDraft(session, session.rows[0]!, [t1]).parts.first === 'pic')
  // not chosen yet: nothing to continue, and it says so
  assert(rowDraft(session, two!, [t1]).parts.continueFrom === null && rowProblems(session, two!, [t1])[0]!.includes('Row 1'))
  session = applyChange(session, { kind: 'row', rowId: one!.id, row: { chosenTakeId: t1.id } })
  const draft = rowDraft(session, session.rows[1]!, [t1])
  assert(draft.parts.first === null && draft.parts.continueFrom?.key === `take:${t1.id}` && draft.parts.continueFrom.audio)
  session = applyChange(session, { kind: 'row', rowId: two!.id, row: { carryAudio: false } })
  assert(rowDraft(session, session.rows[1]!, [t1]).parts.continueFrom!.audio === false && rowProblems(session, session.rows[1]!, [t1]).length === 0)
  assert(chosenTake(session.rows[0]!, [{ ...t1, state: 'failed' }]) === null)
})

test('the stitch plan lists the chosen takes with the frames each continuation drops, or what is missing', () => {
  let session = stringOf(2)
  const t1 = takeOf(uuidv7(), session.rows[0]!.id)
  const t2 = takeOf(uuidv7(), session.rows[1]!.id, { clip: { ...takeOf('x', null).clip, continueFrom: { key: `take:${t1.id}`, audio: true } } })
  assert(stitchPlan(session, [t1, t2]).problems.length === 2)
  session = applyChange(applyChange(session, { kind: 'row', rowId: session.rows[0]!.id, row: { chosenTakeId: t1.id } }), { kind: 'row', rowId: session.rows[1]!.id, row: { chosenTakeId: t2.id } })
  const plan = stitchPlan(session, [t1, t2])
  assert(plan.problems.length === 0 && plan.clips.map((clip) => clip.overlapFrames).join() === `0,${CONTINUE_FRAMES}`)
})

/** Jobs on a temporary workspace with a fake H3 runner and a fake media service that records its assemble jobs. */
async function withString(run: (context: { jobs: ReturnType<typeof createScratchJobs>; store: ReturnType<typeof createScratchStore>; session: ScratchSession; specs: Record<string, unknown>[]; judged: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-video-rows-'))
  try {
    const store = createScratchStore(createDiskFileStore(root))
    const specs: Record<string, unknown>[] = []
    const judged: string[] = []
    const jobs = createScratchJobs({
      store, policies: async () => TEST_POLICIES, workspaceId: () => 'w', inference: () => { throw new Error('no images here') }, seed: () => 7, announce: () => {}, runs: defaultImageRunDeps,
      // the take's last frame, described: a fake judge, so no model is called
      judge: async (_png, options) => { judged.push(options.purpose ?? ''); return { state: 'ready', at: 1, model: 'test', caption: 'June stands at the shop window.', tags: [] } as never },
      runClip: async () => ({ bytes: new Uint8Array(3).fill(1), seconds: 5.17, recipe: { mode: 'quality', task: 'frames' as const, workflow: 'w', model: 'm.safetensors', steps: 20, sampler: 's', scheduler: 's', shift: null, loras: [] } }),
      media: {
        run: async (spec: Record<string, unknown>) => { specs.push(spec); return { outputs: [{ name: 'string.mp4' }] } as never },
        download: async () => new Blob([new Uint8Array(4)]).stream(), cleanup: async () => {},
      } as never,
    }, new Map(), new Map(), new Map())
    let session = await store.create(fresh())
    session = await store.update(session.id, (current) => {
      let next = applyChange(current, { kind: 'addRow' })
      for (const row of next.rows) next = applyChange(next, { kind: 'row', rowId: row.id, row: { words: { shots: [{ id: 'a', at: 0, text: 'A kite over the sea.' }] } } })
      return next
    })
    await run({ jobs, store, session, specs, judged })
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

test('renderRow: a later row waits for the row above, continues its chosen take, and the first finished take is chosen', () => withString(async ({ jobs, store, session, judged }) => {
  const [one, two] = session.rows
  await rejectsAsync(() => jobs.renderRow(session.id, two!.id), 'Row 1 has no finished take')
  await rejectsAsync(() => jobs.renderRow(session.id, 'nope'), 'no such row')
  const [t1] = await jobs.renderRow(session.id, one!.id, { seed: 10 })
  assert(t1!.rowId === one!.id && t1!.tuning.seed === 10 && t1!.clip.continueFrom === null)
  await jobs.wait(session.id, [], 5000)
  assert((await store.session(session.id))!.rows[0]!.chosenTakeId === t1!.id, 'the first finished take is chosen')
  // Scratch has no judge: nothing looks at a take; the row after starts from the ends its row planned
  const ended = await store.take(session.id, t1!.id)
  assert(!ended?.ending && judged.length === 0, JSON.stringify(ended?.ending))
  const [t2] = await jobs.renderRow(session.id, two!.id)
  assert(t2!.rowId === two!.id && t2!.clip.continueFrom?.key === `take:${t1!.id}` && t2!.clip.continueFrom.audio && t2!.clip.first === null)
  await jobs.wait(session.id, [], 5000)
  // a second take of row 1 does not take the choice from the first
  await jobs.renderRow(session.id, one!.id)
  await jobs.wait(session.id, [], 5000)
  assert((await store.session(session.id))!.rows[0]!.chosenTakeId === t1!.id)
  await store.update(session.id, (current) => applyChange(current, { kind: 'row', rowId: two!.id, row: { carryAudio: false, seed: 3 } }))
  const [t3] = await jobs.renderRow(session.id, two!.id)
  assert(t3!.clip.continueFrom!.audio === false && t3!.tuning.seed === 3)
  await jobs.wait(session.id, [], 5000)
}))

test('stitch: refused while a row has no chosen take, else one assemble of the chosen takes with each continuation trimmed', () => withString(async ({ jobs, store, session, specs }) => {
  const [one, two] = session.rows
  await rejectsAsync(() => jobs.stitch(session.id), 'Row 1 has no chosen')
  await jobs.renderRow(session.id, one!.id)
  await jobs.wait(session.id, [], 5000)
  await rejectsAsync(() => jobs.stitch(session.id), 'Row 2 has no chosen')
  await jobs.renderRow(session.id, two!.id)
  await jobs.wait(session.id, [], 5000)
  const item = await jobs.stitch(session.id)
  assert(item.kind === 'video' && item.label === 'Stitched string' && item.origin.by === 'stitch' && item.origin.takes.length === 2)
  await jobs.wait(session.id, [item.id], 5000)
  const assemble = specs.find((spec) => spec.op === 'assemble') as { clips: { overlapFrames?: number; trimStartFrames?: number; transition: string }[]; fps: number; clipAudio: string } | undefined
  // a continuation dissolves over the frames it repeats instead of being cut: H3's copy of them is never exact
  assert(assemble && assemble.fps === 24 && assemble.clipAudio === 'keep' && assemble.clips.map((clip) => clip.transition).join() === 'cut,dissolve'
    && assemble.clips[1]!.overlapFrames === CONTINUE_FRAMES && assemble.clips.every((clip) => clip.trimStartFrames === undefined), JSON.stringify(assemble))
  const done = await store.mediaItem(session.id, item.id)
  assert(done?.state === 'ready' && done.file?.type === 'video/mp4', JSON.stringify(done))
}))

test('the cast: one voice per id for the whole string, every row\'s draft says it, and an older session lifts its rows\' speakers', () => {
  let session = stringOf(2)
  session = applyChange(session, { kind: 'cast', cast: [{ id: 's1', name: ' June ', voice: ' a low warm voice ' }, { id: 'S2', voice: 'a gravelly old man' }] })
  assert(session.cast.map((speaker) => `${speaker.id}|${speaker.name}|${speaker.voice}`).join() === 'S1|June|a low warm voice,S2||a gravelly old man', JSON.stringify(session.cast))
  rejects(() => applyChange(session, { kind: 'cast', cast: [{ id: 'S1', voice: 'a' }, { id: 's1', voice: 'b' }] }), 'twice')
  rejects(() => applyChange(session, { kind: 'cast', cast: [{ id: 'June', voice: 'a' }] }), 'not a voice')
  const [one, two] = session.rows
  session = applyChange(session, { kind: 'row', rowId: two!.id, row: { words: { ...two!.words, speakers: [{ id: 'S3', voice: 'a row of its own' }], lines: [
    { id: 'a', speaker: 'S1', language: 'English', words: 'Hi.', shot: 1, voiceover: false, action: 'waves' },
    { id: 'b', speaker: 'S3', language: 'English', words: 'Yes.', shot: 1, voiceover: false },
  ] } } })
  const later = session.rows[1]!
  assert(rowSpeakers(session, later).map((speaker) => speaker.id).join() === 'S1,S3' && rowSpeakers(session, session.rows[0]!).length === 0, 'the cast for its ids, else the row\'s own')
  const draft = rowDraft(session, later, [])
  assert(draft.words.speakers[0]!.name === 'June' && draft.words.lines[0]!.action === 'waves', JSON.stringify(draft.words))
  const old = upgradeSession({ ...session, cast: undefined } as unknown as ScratchSession, 'quality')
  assert(old.cast.map((speaker) => speaker.id).join() === 'S3' && old.cast[0]!.voice === 'a row of its own', JSON.stringify(old.cast))
  assert(upgradeSession(session, 'quality').cast.length === 2 && newSession({ id: uuidv7(), name: 'x', mode: 'quality', now: 1 }).cast.length === 0)
  void one
})
