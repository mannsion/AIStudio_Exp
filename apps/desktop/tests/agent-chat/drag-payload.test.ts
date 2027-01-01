import { test } from 'bun:test'
import { decodeAgentAttachmentDrag, encodeAgentAttachmentDrag, pictureAttachment } from '../../src/components/agent-chat/drag-payload.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const SESSION = '01890000-0000-7000-8000-000000000001'
const image = (n: number) => `01890000-0000-7000-8000-00000000000${n}`

test('a drag payload round-trips any registered attachment kind, including a multi-selection', () => {
  const items = [
    { kind: 'scratch-image', sessionId: SESSION, imageId: image(2), label: 'First' },
    { kind: 'scratch-image', sessionId: SESSION, imageId: image(3), label: 'Second' },
  ]
  assert(JSON.stringify(decodeAgentAttachmentDrag(encodeAgentAttachmentDrag(items))) === JSON.stringify(items))
})

test('decoding never throws on garbage, and drops what the attachment registry does not accept', () => {
  assert(decodeAgentAttachmentDrag('not json').length === 0)
  assert(decodeAgentAttachmentDrag('{}').length === 0)
  assert(decodeAgentAttachmentDrag(JSON.stringify({ attachment: { kind: 'other', id: 'x' }, label: 'x' })).length === 0, 'unknown kind')
  assert(decodeAgentAttachmentDrag(JSON.stringify({ attachment: { kind: 'scratch-image', sessionId: 's', imageId: 'i' }, label: 'x' })).length === 0, 'invalid ids')
  assert(decodeAgentAttachmentDrag(JSON.stringify([{ attachment: { kind: 'scratch-image', sessionId: SESSION, imageId: image(2) }, label: 'x' }, { nonsense: true }])).length === 1)
})

test('a dragged picture attaches as its plugin\'s own attachment, else as the shared picture kind', () => {
  const base = { ref: { source: 'import', ref: 'a/b' }, label: 'Photo', thumbnailUrl: '/t' }
  assert(JSON.stringify(pictureAttachment(base)) === JSON.stringify({ kind: 'picture', source: 'import', ref: 'a/b', label: 'Photo' }))
  const own = { kind: 'scratch-image', sessionId: SESSION, imageId: image(2) }
  assert(JSON.stringify(pictureAttachment({ ...base, attachment: own })) === JSON.stringify({ ...own, label: 'Photo' }))
})
