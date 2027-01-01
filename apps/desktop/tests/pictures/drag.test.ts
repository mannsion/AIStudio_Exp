import { test } from 'bun:test'
import { decodePictureDrag, encodePictureDrag, isFileDrag, isPictureDrag, PICTURE_MIME } from '../../src/lib/pictures/drag.ts'
import type { DraggedPicture } from '../../src/lib/pictures/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const item = (ref: string, extra: Partial<DraggedPicture> = {}): DraggedPicture => ({ ref: { source: 'scratch-image', ref }, label: `Picture ${ref}`, thumbnailUrl: `/api/pictures/scratch-image/${ref}?thumb=128`, ...extra })
const transfer = (types: string[]) => ({ dataTransfer: { types } as unknown as DataTransfer })

test('a picture drag round-trips, a selection included', () => {
  const items = [item('a'), item('b', { attachment: { kind: 'scratch-image', sessionId: 's', imageId: 'i' } })]
  assert(JSON.stringify(decodePictureDrag(encodePictureDrag(items))) === JSON.stringify(items))
  assert(decodePictureDrag(encodePictureDrag([])).length === 0)
})

test('decoding never throws on garbage, and drops each malformed item alone', () => {
  assert(decodePictureDrag('not json').length === 0)
  assert(decodePictureDrag('').length === 0)
  assert(decodePictureDrag('null').length === 0)
  assert(decodePictureDrag('{}').length === 0)
  assert(decodePictureDrag(JSON.stringify([item('a'), { nonsense: true }, null, 3, { ...item('b'), ref: { source: 'x' } }, { ...item('c'), label: 7 }, { ...item('d'), thumbnailUrl: null }, { ...item('e'), ref: { source: '', ref: 'e' } }])).map((entry) => entry.ref.ref).join() === 'a')
  assert(decodePictureDrag(JSON.stringify(item('single'))).length === 1, 'a lone item reads as a list of one')
})

test('malformed metadata or attachment is dropped, the picture stays', () => {
  const [read] = decodePictureDrag(JSON.stringify([{ ...item('a'), metadata: { schema: 'other' }, attachment: { id: 1 } }]))
  assert(read && !('metadata' in read) && !('attachment' in read))
  const [kept] = decodePictureDrag(JSON.stringify([{ ...item('a'), metadata: { schema: 'aistudio.picture/1' }, attachment: { kind: 'scratch-image' } }]))
  assert(kept?.metadata && kept.attachment)
})

test('picture and file drags are told apart by their types', () => {
  assert(isPictureDrag(transfer([PICTURE_MIME, 'text/plain'])))
  assert(!isPictureDrag(transfer(['Files'])))
  assert(!isPictureDrag({ dataTransfer: null }))
  assert(isFileDrag(transfer(['Files'])))
  assert(!isFileDrag(transfer([PICTURE_MIME])))
  assert(!isFileDrag({ dataTransfer: null }))
})

test('a picture dropped back onto its own place is left out; pictures from elsewhere pass', async () => {
  const { fromElsewhere } = await import('../../src/lib/pictures/drag.ts')
  const item = (source: string, ref: string) => ({ ref: { source, ref }, label: ref, thumbnailUrl: '/t' })
  const items = [item('detail-reference', 's1/r1'), item('detail-reference', 's2/r9'), item('detail-version', 's1/v1'), item('import', 'i1')]
  const kept = fromElsewhere(items, { sources: ['detail-reference'], container: 's1' }).map((one) => `${one.ref.source}:${one.ref.ref}`)
  if (kept.join() !== 'detail-reference:s2/r9,detail-version:s1/v1,import:i1') throw new Error(kept.join())
  if (fromElsewhere(items, null).length !== 4) throw new Error('no place keeps everything')
})
