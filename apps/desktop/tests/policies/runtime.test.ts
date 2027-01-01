import { test } from 'bun:test'
import { QWEN_ENGINE } from '../support/agent-docs.ts'
import * as v from 'valibot'
import { createAgentValidation } from '../../src/lib/agents/validation.ts'
import { conversationBudget, estimateTokens } from '../../src/lib/agents/context.ts'
import { renderTemplate } from '../../src/lib/agent-docs/format.ts'
import { createImageValidation } from '../../src/plugins/image-edit/make/contracts/validation.ts'
import { decodeSettingsDocument } from '../../src/lib/settings-engine/documents.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { createWorkspaceConfigurationReader } from '../../src/server/policies/configuration.ts'
import { createPolicyReader } from '../../src/server/policies/store.ts'
import { TEST_CATALOG, TEST_POLICIES, withSettingsFixture } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>) {
  try { await operation() } catch { return }
  throw new Error('Expected operation to reject')
}

test('runtime policies follow vault edits and constrain the next asset operation without seed fallback', () => withSettingsFixture(async ({ engine, workspace }) => {
  const policies = createPolicyReader(engine)
  const sessions = createImageSessionStore(workspace, () => {}, createWorkspaceConfigurationReader(engine))
  const original = await policies()
  await engine.update('global', 'app/policies', (value) => {
    const next = structuredClone(value) as typeof original
    next.validation.nameChars = 5
    next.polling.elapsedMs = original.polling.elapsedMs + 17
    return next
  })
  const changed = await policies()
  assert(changed.validation.nameChars === 5 && changed.polling.elapsedMs === original.polling.elapsedMs + 17)
  await rejects(() => sessions.create({ name: 'Too long', engine: QWEN_ENGINE }))
  assert((await sessions.create({ name: 'Short', engine: QWEN_ENGINE })).name === 'Short')
  const exported = await engine.export('workspace')
  const exportedPolicy = decodeSettingsDocument('app/policies.json', exported['app/policies.json']).value as typeof original
  assert(exportedPolicy.validation.nameChars === 5)
  await rejects(() => engine.read('workspace', 'app/policies'))
}))

test('captured policy controls attachment, generation, token and compaction bounds', async () => {
  const policies = structuredClone(TEST_POLICIES)
  policies.agents.attachments = 1
  policies.images.steps.max = 3
  policies.agents.charactersPerToken = 2
  policies.agents.conversationContextFraction = 0.25
  policies.agents.conversationMinTokens = 100
  const attachments = [0, 1].map(() => ({ kind: 'scratch-image', sessionId: crypto.randomUUID(), imageId: crypto.randomUUID() }))
  await rejects(() => v.parse(createAgentValidation(policies).agentAttachmentsSchema, attachments))
  assert(v.parse(createAgentValidation(policies).agentAttachmentsSchema, attachments.slice(0, 1)).length === 1)
  await rejects(() => v.parse(createImageValidation(policies).imageStepsSchema, 4))
  assert(estimateTokens('abcdefgh', policies.agents) === 4)
  assert(conversationBudget(2000, policies.agents) === 500 && conversationBudget(100, policies.agents) === 100)
})

test('valid nested templates converge without an arbitrary expansion depth cap', () => {
  const count = 80
  const template = '{{#enabled}}'.repeat(count) + 'kept' + '{{/enabled}}'.repeat(count)
  assert(renderTemplate(template, { enabled: true }) === 'kept')
  assert(renderTemplate(template, { enabled: false }) === '')
})
