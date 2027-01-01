import { test } from 'bun:test'
import { createRequirementService } from '../../src/server/setup/requirements.ts'
import type { ControlStatus, ControlService, StartServicesRequest } from '../../../../infrastructure/conductor/server/control/types.ts'
import type { ModelsStatus } from '../../src/lib/models-gate/types.ts'
import type { GateRequirementSet as ModelsRequirementSet } from '../../src/server/models-gate/gate.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
async function rejects(run: () => Promise<unknown>) { try { await run() } catch { return }; throw new Error('Expected rejection') }
function fixture() {
  const service = (id: string, state: ControlService['state'], mode: ControlService['mode'] = 'local'): ControlService => ({ id, label: id, state, mode, detail: `${id} ${state}`, model: null, modelService: false, allowedModes: ['local', 'remote'], current: true })
  const control: ControlStatus = { docker: { state: 'available', message: null }, services: [service('foundation', 'healthy'), service('images', 'stopped'), service('browser', 'healthy'), service('remote', 'healthy', 'remote')], operation: null, bootstrapServices: ['foundation'], pollMs: 10, network: { app: 'http://fixture', gateway: 'http://fixture', notice: null } }
  const models: ModelsStatus = { weightroom: { ok: true }, models: [], problems: [], ready: true }
  const downloads: ModelsRequirementSet[] = [], inspections: ModelsRequirementSet[] = [], starts: StartServicesRequest[] = []
  const bridge = createRequirementService({ models: { status: async (input) => { inspections.push(input!); return structuredClone(models) }, start: async (input) => { downloads.push(input!); return structuredClone(models) } }, control: { status: async () => structuredClone(control), start: async (input) => { starts.push(input); for (const id of input.services) control.services.find((service) => service.id === id)!.state = 'starting'; return structuredClone(control) } } })
  return { bridge, control, models, downloads, inspections, starts }
}
test('plugin requirement bridge forwards only its declared model groups and never requests any runtime model', async () => {
  const f = fixture()
  const status = await f.bridge.read({ services: ['browser', 'remote'], modelGroups: ['image', 'image'] })
  assert(status.ready && status.services.length === 2)
  assert(JSON.stringify(f.inspections) === JSON.stringify([{ groups: ['image'] }]))
  assert(!f.downloads.length && !f.starts.length)
})
test('invalid or unconfigured service requirements cannot queue model acquisition', async () => {
  const f = fixture()
  await rejects(() => f.bridge.install({ services: ['unknown'], modelGroups: ['image'] }))
  for (const state of ['disabled', 'needs-configuration', 'unavailable'] as const) {
    f.control.services.find((service) => service.id === 'images')!.state = state
    assert(!(await f.bridge.install({ services: ['images'], modelGroups: ['image'] })).ready)
  }
  f.control.services.find((service) => service.id === 'remote')!.state = 'unhealthy'
  assert(!(await f.bridge.install({ services: ['remote'], modelGroups: ['image'] })).ready)
  assert(!f.downloads.length && !f.starts.length)
})
test('paused model work retains its state and cannot start consumers before acquisition is ready', async () => {
  const f = fixture(); f.models.ready = false
  f.models.models = [{ key: 'fixture', group: 'image', title: 'Image', state: 'paused', progress: null, error: null }]
  const status = await f.bridge.install({ services: ['images'], modelGroups: ['image'] })
  assert(!status.ready && status.models[0].state === 'paused' && !f.starts.length && f.downloads.length === 1)
})
test('ready acquisition starts only the missing local workers and never restarts remote, foundation or active services', async () => {
  const f = fixture()
  const requirements = { services: ['images', 'browser', 'remote', 'foundation'], modelGroups: ['image' as const] }
  const first = await f.bridge.install(requirements)
  assert(!first.ready && JSON.stringify(f.starts) === JSON.stringify([{ services: ['images'] }]))
  await f.bridge.install(requirements)
  assert(f.starts.length === 1)
  f.control.services.find((service) => service.id === 'images')!.state = 'healthy'
  assert((await f.bridge.read(requirements)).ready)
})
