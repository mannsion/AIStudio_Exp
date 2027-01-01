import { test } from 'bun:test'
import { createContextPublisher } from '../../src/server/events/contexts.ts'
import { createTestHub } from '../../../../infrastructure/conductor/backplane/testing.ts'
import { decodeJson } from '../../../../infrastructure/conductor/backplane/contract.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('contexts publish credential-free values to KV, skip unchanged revisions, delete on seal and republish after reconnect', async () => {
  const hub = createTestHub()
  const transport = hub.client()
  let model = 'm1'
  let puts = 0
  const watch = transport.kvWatch('>', () => { puts++ })
  const contexts = createContextPublisher(() => transport, {
    global: async () => ({ providers: [{ id: 'openai', enabled: true, hasKey: true }] }),
    workspace: async (storeId) => storeId === 'closed' ? null : ({ agentChoices: { hero: { model } } }),
  })
  await contexts.publishGlobal()
  await contexts.publishWorkspace('w1')
  await contexts.publishWorkspace('closed')
  assert([...hub.kv.keys()].sort().join() === 'global.conductor,workspace.w1.conductor')
  const value = decodeJson<{ revision: string; storeId: string }>(hub.kv.get('workspace.w1.conductor')!.value)
  assert(value.storeId === 'w1' && typeof value.revision === 'string')
  assert(!JSON.stringify([...hub.kv.values()].map((entry) => decodeJson(entry.value))).includes('apiKey'))

  await contexts.republishAll()
  assert(puts === 2, 'unchanged values are not rewritten')
  model = 'm2'
  await contexts.publishWorkspace('w1')
  assert(puts === 3)

  await contexts.publishWorkspace('bad.id')
  assert(!hub.kv.has('workspace.bad.id.conductor'), 'unsafe store ids never become keys')

  hub.setConnected(false)
  await contexts.publishWorkspace('w1')
  hub.setConnected(true)
  await contexts.reconnected()
  assert(puts === 5, 'a reconnect republishes global and every open workspace')

  await contexts.removeAllWorkspaces()
  assert([...hub.kv.keys()].join() === 'global.conductor' && contexts.openWorkspaces().length === 0)
  watch()
})
