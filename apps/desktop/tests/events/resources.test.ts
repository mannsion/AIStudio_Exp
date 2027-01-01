import { test } from 'bun:test'
import { QueryClient } from '@tanstack/react-query'
import { applyEvent } from '../../src/lib/events/apply.ts'
import { changedBy, reads, resources } from '../../src/lib/events/resources.ts'
import type { HubEvent } from '../../src/lib/events/contract.ts'

/** Events name what they changed, queries declare what they read: only matching queries refresh, in any cache. */
function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const event = (scope: HubEvent['scope'], topic: HubEvent['topic'], payload: unknown) => ({ scope, topic, seq: 1, at: 0, payload }) as HubEvent

test('settings and file events name scoped resources; reads match by prefix', () => {
  const global = changedBy(event('global', 'settings.changed', { ids: ['app/catalog'] }))
  assert(reads([resources.settings('global', 'app/catalog')], global))
  assert(!reads([resources.settings('workspace', 'app/catalog')], global), 'scopes never mix')
  const file = changedBy(event('workspace:w', 'files.changed', { paths: ['scratch/images/s1/images/i/metadata.json'] }))
  assert(reads([resources.files('workspace', 'scratch/images/s1/')], file))
  assert(reads([resources.files('workspace', 'scratch/images/')], file))
  assert(!reads([resources.files('workspace', 'scratch/images/s2/')], file), 'another session is untouched')
  assert(!reads(undefined, file), 'a query without reads never refreshes from events')
  assert(reads([resources.storage], changedBy(event('global', 'resync', {}))), 'a resync refreshes everything that reads anything')
})

test('a workspace setting is read from both scopes', () => {
  const declared = resources.effectiveSettings('workspace/settings')
  assert(reads(declared, changedBy(event('global', 'settings.changed', { ids: ['workspace/settings'] }))))
  assert(reads(declared, changedBy(event('workspace:w', 'settings.changed', { ids: ['workspace/settings'] }))))
})

test('applyEvent patches queries that can apply the event and returns only the rest to refetch', () => {
  const client = new QueryClient()
  const seed = (queryKey: string[], meta: object, data: unknown) => { client.getQueryCache().build(client, { queryKey, meta }); client.setQueryData(queryKey, data) }
  seed(['run', 's1'], { reads: [resources.run('s1')], apply: (_data: unknown, e: HubEvent) => e.topic === 'image.run' ? e.payload : undefined }, null)
  seed(['sessions'], { reads: [resources.files('workspace', 'scratch/images/')] }, [])
  seed(['other'], { reads: [resources.run('s2')] }, 1)
  const run = { id: 'r', ownerId: 's1', outputId: 'o', kind: 'generate', phase: 'running', running: true, stage: 'Sampling', progress: null, startedAt: 1, finishedAt: null, error: null }
  assert(applyEvent(client, event('workspace:w', 'image.run', run)).length === 0)
  assert((client.getQueryData(['run', 's1']) as { stage: string }).stage === 'Sampling', 'patched in place')
  const stale = applyEvent(client, event('workspace:w', 'files.changed', { paths: ['scratch/images/s1/session.json'] }))
  assert(stale.length === 1 && stale[0].queryKey[0] === 'sessions')
})
