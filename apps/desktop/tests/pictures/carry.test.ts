import { test } from 'bun:test'
import { copiedPicture, defaultStoredPicture, madePicture } from '../../src/lib/pictures/carry.ts'
import { parsePictureKey, pictureKey, type PictureMetadata } from '../../src/lib/pictures/types.ts'

/** The pure carry helpers: a copy keeps records and adds one step; a made picture starts fresh with its sources. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const source = (extra: Partial<PictureMetadata> = {}): PictureMetadata => ({
  schema: 'aistudio.picture/1', ref: { source: 'scratch-image', ref: 's/i' }, label: 'A cat', width: 8, height: 8, bytes: 3, contentType: 'image/png', createdAt: 1, made: null,
  origin: { by: 'generated' }, lineage: [{ ref: { source: 'edit-version', ref: 'v0' }, label: 'older', how: 'edited', at: 5 }], ...extra,
})

test('copiedPicture keeps origin, lineage, vision and judge, and appends a copied step', () => {
  const vision = { version: 1, state: 'unavailable', at: 1, reason: 'off' } as const
  const judge = { state: 'unavailable', at: 1, reason: 'none' } as const
  const copy = copiedPicture(source({ vision, judge }), 99)
  assert(copy.origin.by === 'generated' && copy.vision === vision && copy.judge === judge)
  assert(copy.lineage.length === 2 && copy.lineage[0].label === 'older')
  assert(copy.lineage[1].how === 'copied' && copy.lineage[1].at === 99 && copy.lineage[1].label === 'A cat' && pictureKey(copy.lineage[1].ref) === 'scratch-image:s/i')
})

test('copiedPicture leaves vision and judge out when the source has none', () => {
  const copy = copiedPicture(source(), 1)
  assert(!('vision' in copy) && !('judge' in copy))
})

test('madePicture starts fresh with the pictures the run read in its lineage', () => {
  const made = madePicture({ by: 'edited' }, [
    { ref: { source: 'edit-version', ref: 'a' }, label: 'Base', how: 'edited' },
    { ref: { source: 'import', ref: 'b' }, label: 'Pose', how: 'reference' },
  ], 7)
  assert(made.origin.by === 'edited' && !made.vision && !made.judge)
  assert(made.lineage.length === 2 && made.lineage[1].how === 'reference' && made.lineage.every((step) => step.at === 7))
})

test('defaultStoredPicture reads an old record as made by the plugin\'s operation, with nothing known before', () => {
  const stored = defaultStoredPicture('derived')
  assert(stored.origin.by === 'derived' && stored.lineage.length === 0 && !stored.vision)
})

test('picture keys round trip, refs may contain colons and slashes', () => {
  const ref = { source: 'detail-version', ref: 'a/b:c' }
  const parsed = parsePictureKey(pictureKey(ref))
  assert(parsed && parsed.source === ref.source && parsed.ref === ref.ref)
  assert(parsePictureKey('nocolon') === null && parsePictureKey(':x') === null && parsePictureKey('x:') === null)
})
