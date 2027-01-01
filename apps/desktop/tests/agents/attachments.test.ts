import { test } from 'bun:test'
import * as v from 'valibot'
import { createAgentAttachmentRegistry } from '../../src/lib/agents/attachments.ts'
import { createAgentValidation } from '../../src/lib/agents/validation.ts'
import { scratchImageAttachmentContract, parseScratchImageAttachment } from '../../src/plugins/image-edit/make/contracts/attachments.ts'
import { agentAttachmentPayload } from '../../src/plugins/registry/attachments.ts'
import { TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function rejects(operation: () => unknown) { try { operation() } catch { return }; throw new Error('Expected invalid attachment rejection') }

test('image attachment wire format stays unchanged while presentation metadata and identity belong to its plugin', () => {
  const item = { kind: 'scratch-image', sessionId: crypto.randomUUID(), imageId: crypto.randomUUID() }
  const payload = agentAttachmentPayload({ ...item, label: 'Client-only image title' })
  assert(JSON.stringify(payload) === JSON.stringify(item))
  assert(JSON.stringify(parseScratchImageAttachment(item)) === JSON.stringify(item))
  rejects(() => parseScratchImageAttachment({ ...item, imageId: '../other-file' }))
  rejects(() => parseScratchImageAttachment({ ...item, undeclared: true }))
  const registry = createAgentAttachmentRegistry([scratchImageAttachmentContract])
  assert(registry.key(item) !== registry.key({ ...item, sessionId: crypto.randomUUID() }), 'different plugin references cannot collide by image ID alone')
})

test('new attachment kinds register without changing the shared agent schema and retired history remains readable', () => {
  const schema = v.strictObject({ kind: v.literal('document.reference'), document: v.string(), anchor: v.pipe(v.number(), v.integer()) })
  const parse = (value: unknown) => v.parse(schema, value)
  const registry = createAgentAttachmentRegistry([{ kind: 'document.reference', parse, payload: (value) => parse({ kind: value.kind, document: value.document, anchor: value.anchor }), key: (value) => `document:${value.document}:${value.anchor}` }])
  const item = { kind: 'document.reference', document: 'fixture', anchor: 4 }
  assert(JSON.stringify(registry.parse(item)) === JSON.stringify(item))
  const retired = { kind: 'removed-plugin.reference', value: { preserved: [1, true, 'old data'] } }
  assert(JSON.stringify(registry.stored(retired)) === JSON.stringify(retired))
  rejects(() => registry.parse(retired))
  rejects(() => registry.stored({ kind: 'removed-plugin.reference', value: () => 'not JSON' }))
  assert(v.parse(createAgentValidation(null).agentAttachmentsSchema, [retired]).length === 1)
  rejects(() => v.parse(createAgentValidation(TEST_POLICIES).agentAttachmentsSchema, [retired]))
})
