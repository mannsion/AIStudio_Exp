import { test } from 'bun:test'
import { applyChange } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { newSession, upgradeSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { placeInRow, rowMediaUses, rowRoleProblem, rowsWithoutMedia, unplaceInRow, retimeRowGuide } from '../../../src/plugins/video/scratch/domain/row-place.ts'
import { carriedRefs, rowDraft, rowRefs, rowTask } from '../../../src/plugins/video/scratch/domain/rows.ts'
import { uuidv7 } from '../../../src/lib/ids.ts'
import type { MediaItem, ScratchSession, ScratchTake } from '../../../src/plugins/video/scratch/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const item = (id: string, kind: MediaItem['kind'] = 'picture'): MediaItem => ({
  id, kind, label: id, state: 'ready', origin: { by: 'upload', filename: null }, createdAt: 1, error: null,
  file: { ext: 'png', type: 'image/png', bytes: 1, width: 64, height: 64, seconds: kind === 'picture' ? null : 5, audio: kind === 'video' ? true : null },
})
const twoRows = () => applyChange(newSession({ id: uuidv7(), name: 'S', mode: 'quality', now: 1 }), { kind: 'addRow' })
const put = (session: ScratchSession, row: number, media: MediaItem, role: Parameters<typeof placeInRow>[3], options?: Parameters<typeof placeInRow>[4]): ScratchSession => {
  const result = placeInRow(session, session.rows[row - 1]!.id, media, role, options)
  if ('problem' in result) throw new Error(result.problem)
  return { ...session, rows: session.rows.map((each) => each.id === result.row.id ? result.row : each) }
}
const readyTake = (id: string, rowId: string): ScratchTake => ({ id, rowId, number: 1, state: 'ready', frames: 362 } as ScratchTake)

test('only row 1 takes a first frame and only a later row continues; references go on any row', () => {
  assert(rowRoleProblem('first', true) === null && rowRoleProblem('last', false) === null && rowRoleProblem('guide', false) === null)
  assert(rowRoleProblem('first', false)?.includes('Only row 1'))
  assert(rowRoleProblem('picture', true) === null && rowRoleProblem('picture', false) === null && rowRoleProblem('video', false) === null && rowRoleProblem('audio', false) === null)
  assert(rowRoleProblem('audio_at', false) === null && rowRoleProblem('control', false) === null)
  assert(rowRoleProblem('continue', false) !== null)
})

test('a row holds every input at once; with a reference its start and end become guides', () => {
  let session = twoRows()
  session = put(session, 1, item('first'), 'first')
  session = put(session, 1, item('end'), 'last')
  session = put(session, 1, item('guide'), 'guide', { at: 2 })
  const exact = rowDraft(session, session.rows[0]!, []).parts
  assert(exact.first === 'first' && exact.last === 'end' && exact.pictures.length === 0, JSON.stringify(exact))

  session = put(session, 1, item('june'), 'picture', { name: 'June' })
  session = put(session, 1, item('voice', 'audio'), 'audio', { speaker: 'S1' })
  const row = session.rows[0]!
  assert(row.first === 'first' && row.media.last === 'end' && row.media.pictures[0]?.name === 'June' && row.media.audios.length === 1, JSON.stringify(row))
  assert(rowTask(session, row) === 'references')

  const parts = rowDraft(session, row, []).parts
  assert(parts.first === null && parts.last === null && parts.pictures.length === 1 && parts.audios.length === 1, JSON.stringify(parts))
  assert(parts.guides.some((guide) => guide.key === 'first' && guide.at === 0), 'the start picture is a guide at 0 s')
  assert(parts.guides.some((guide) => guide.key === 'end' && guide.at === row.seconds), 'the end picture is a guide at the row\u2019s length')
  assert(parts.guides.some((guide) => guide.key === 'guide' && guide.at === 2), 'its own guide stays')

  // a later row continues the take above as a reference video, ahead of its own
  const take = readyTake('t1', session.rows[0]!.id)
  session = { ...session, rows: session.rows.map((each, at) => at === 0 ? { ...each, chosenTakeId: 't1' } : each) }
  const later = rowDraft(session, session.rows[1]!, [take]).parts
  assert(later.continueFrom !== null && later.videos[0]?.use === 'continue' && later.first === null, JSON.stringify(later))
  assert(later.videos[0]?.last === 124, 'only the take\u2019s last 124 frames go in: a whole 15 s take runs the text encoder out of memory')
})

test('a row with carryRefs takes the row above\u2019s pictures and audios; without it none; its own name wins', () => {
  let session = twoRows()
  session = put(session, 1, item('june'), 'picture', { name: 'June' })
  session = put(session, 1, item('voice', 'audio'), 'audio', { speaker: 'S1' })
  const second = session.rows[1]!
  assert(second.carryRefs === true, 'a new row carries')
  const carried = rowRefs(session, second.id)
  assert(carried.pictures.length === 1 && carried.pictures[0]!.name === 'June' && carried.audios.length === 1 && carried.videos.length === 0, JSON.stringify(carried))
  assert(carriedRefs(session, second.id).pictures[0]!.from === 1)
  assert(rowTask(session, second) === 'references')

  const off = applyChange(session, { kind: 'row', rowId: second.id, row: { carryRefs: false } })
  const none = rowRefs(off, second.id)
  assert(none.pictures.length === 0 && none.audios.length === 0, JSON.stringify(none))
  assert(rowTask(off, off.rows[1]!) === 'frames')

  const own = put(session, 2, item('june2'), 'picture', { name: 'June' })
  const replaced = rowRefs(own, second.id).pictures
  assert(replaced.length === 1 && replaced[0]!.key === 'june2', JSON.stringify(replaced))
})

test('unplace, retime, uses and a deleted item work across a row’s inputs', () => {
  let session = twoRows()
  session = put(session, 2, item('a'), 'guide', { at: 1 })
  session = put(session, 2, item('b'), 'guide', { at: 3 })
  const rowId = session.rows[1]!.id
  const moved = retimeRowGuide(session, rowId, 0, 4)
  assert(moved.media.guides.map((guide) => guide.key).join() === 'b,a', JSON.stringify(moved.media.guides))
  const one = unplaceInRow(session, rowId, 'guide', 1)
  assert(one.media.guides.length === 1 && one.media.guides[0]!.key === 'a')
  assert(rowMediaUses(session, 'b').length === 1 && rowMediaUses(session, 'b')[0]!.row === 2)
  const cleaned = rowsWithoutMedia(session.rows, 'a')
  assert(cleaned[1]!.media.guides.length === 1 && cleaned[1]!.media.guides[0]!.key === 'b')
  const old = { ...session, rows: session.rows.map(({ media: _media, carryRefs: _carry, ...rest }) => rest), rowsFrom: 'references' } as unknown as Partial<ScratchSession> & { id: string }
  const read = upgradeSession(old, 'quality')
  assert(!('rowsFrom' in read) && read.rows.every((row) => Array.isArray(row.media.pictures) && row.media.last === null && row.carryRefs === true), 'an older session reads without rowsFrom, its rows empty and carrying')
})
