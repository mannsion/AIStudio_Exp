import { test } from 'bun:test'
import { validatePluginManifests } from '../../src/lib/plugins/registry.ts'
import type { PluginManifest } from '../../src/lib/plugins/contracts.ts'
import { pluginManifests } from '../../src/plugins/registry/manifests.ts'
import { createCapability } from '../../src/lib/plugins/host/capabilities.ts'
import { createPluginBackends, serverCapability } from '../../src/server/plugins/backend.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejects(operation: () => unknown | Promise<unknown>, text: string) { try { await operation() } catch (error) { assert(String(error).includes(text), String(error)); return }; throw new Error('Expected rejection') }
function manifest(id: string): PluginManifest {
  return { id, contractVersion: 1, version: 1, label: id, description: id, colors: { light: '#336699', dark: '#6699cc' }, sectionId: id, basePath: `/${id}`, workspace: 'optional', agents: [], requirements: { services: [], modelGroups: [], proxyAgents: [] }, capabilities: { provides: [], requires: [] }, api: { modules: [], paths: [] } }
}

test('installed plugin declarations have unique ownership and compatible capability versions', async () => {
  validatePluginManifests(pluginManifests)
  await rejects(() => validatePluginManifests([{ ...manifest('alpha'), contractVersion: 2 } as unknown as PluginManifest]), 'Unsupported plugin host contract version')
  await rejects(() => validatePluginManifests([pluginManifests[0], pluginManifests[0]]), 'duplicate plugin ID')
  await rejects(() => validatePluginManifests([{ ...manifest('alpha'), basePath: '/settings/alpha' }]), 'reserved')
  await rejects(() => validatePluginManifests([manifest('alpha'), { ...manifest('beta'), basePath: '/alpha/child' }]), 'overlapping')
  await rejects(() => validatePluginManifests([{ ...manifest('alpha'), api: { modules: ['src/plugins/beta/client/api.ts'], paths: [] } }]), 'ownership')
  await rejects(() => validatePluginManifests([{ ...manifest('alpha'), api: { modules: [], paths: ['/api/internal/'] } }]), 'API path')
  const alpha = { ...manifest('alpha'), agents: [{ id: 'first-agent', subject: 'shared-subject', document: 'alpha/{subject}/doc.json' }] }
  const beta = { ...manifest('beta'), agents: [{ id: 'second-agent', subject: 'shared-subject', document: 'beta/{subject}/doc.json' }] }
  await rejects(() => validatePluginManifests([alpha, beta]), 'more than one owning plugin')
  const provider = { ...manifest('provider'), capabilities: { provides: [{ id: 'shared-data', version: 1 }], requires: [] } }
  const consumer = { ...manifest('consumer'), capabilities: { provides: [], requires: [{ id: 'shared-data', version: 2 }] } }
  await rejects(() => validatePluginManifests([provider, consumer]), 'unavailable capability version')
  await rejects(() => validatePluginManifests([{ ...provider, capabilities: { ...provider.capabilities, requires: [{ id: 'consumer-data', version: 1 }] } }, { ...consumer, capabilities: { provides: [{ id: 'consumer-data', version: 1 }], requires: [{ id: 'shared-data', version: 1 }] } }]), 'dependency cycle')
})

test('server capability access requires the declared ABI', async () => {
  const token = createCapability<{ read(): string }>('shared-data', 1)
  const provider = { ...manifest('provider'), capabilities: { provides: [token], requires: [] } }
  const consumer = { ...manifest('consumer'), capabilities: { provides: [], requires: [token] } }
  const registry = createPluginBackends([provider, consumer], [
    { id: provider.id, context: { private: 'provider' }, subjects: [], attachments: {}, capabilities: [serverCapability(token, { read: () => 'approved' })] },
    { id: consumer.id, context: { private: 'consumer' }, subjects: [], attachments: {}, capabilities: [] },
  ])
  assert(registry.scope('consumer').own<{ private: string }>().private === 'consumer')
  assert((await registry.scope('consumer').require(token)).read() === 'approved')
  await rejects(() => registry.scope('consumer').require(createCapability('shared-data', 2)), 'does not declare')
  await rejects(() => registry.scope(null).own(), 'executing owner')
})
