import { test } from 'bun:test'
import { createSetupAccess } from '../../src/server/setup/access.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('runtime setup permits only its dedicated facades and bootstrap reads before readiness', async () => {
  let reads = 0
  const access = createSetupAccess(async () => { reads++; return { ready: false } })
  for (const filename of ['src/lib/setup/api.ts', 'src/lib/setup/runtime-api.ts']) {
    assert(await access({ kind: 'serverFn', meta: { filename, name: 'fixtureSetupAction' } }) === null)
  }
  for (const [filename, name] of [['src/lib/startup/api.ts', 'getStartupStatus'], ['src/lib/global-settings/api.ts', 'prepareGlobalSettings'], ['src/lib/policies/api.ts', 'getPolicies'], ['src/lib/catalog/api.ts', 'getCatalog']]) {
    assert(await access({ kind: 'serverFn', meta: { filename, name } }) === null)
  }
  assert(reads === 0)
  for (const filename of ['src/lib/app-settings.ts', 'src/lib/providers/index.ts', 'src/lib/secrets.ts', 'src/lib/settings-engine/api.ts', 'src/lib/plugins/api.ts', 'src/lib/workspaces/api.ts']) {
    assert((await access({ kind: 'serverFn', meta: { filename, name: 'getWorkspaceSession' } }))?.status === 428, 'Normal application/configuration APIs cannot be used to escape setup')
  }
  assert((await access({ kind: 'serverFn', meta: { filename: 'untrusted/src/lib/setup/api.ts', name: 'configure' } }))?.status === 428)
})

test('a setup receipt alone does not open the application; once ready, access stays admitted', async () => {
  let ready = false
  const access = createSetupAccess(async () => ({ ready, complete: true }))
  const target = { kind: 'serverFn' as const, meta: { filename: 'src/lib/app-settings.ts', name: 'getAppSettings' } }
  assert((await access(target))?.status === 428)
  ready = true
  assert(await access(target) === null)
  ready = false
  assert(await access(target) === null, 'a passed runtime gate stays passed')
  const offline = createSetupAccess(async () => { throw new Error('private runtime failure') })
  const denied = await offline(target)
  assert(denied?.status === 428 && !(await denied.text()).includes('private runtime failure'))
})

test('runtime gate protects encoded asset/API paths but leaves its HTML, assets and authenticated repository reachable', async () => {
  const access = createSetupAccess(async () => ({ ready: false }))
  for (const pathname of ['/api/images/session/image', '/%61pi/images/session/image', '/API/heroes/id', '/ignored/../api/images/id']) assert((await access({ kind: 'request', pathname }))?.status === 428)
  for (const pathname of ['/', '/settings/providers', '/settings/plugins', '/health', '/assets/index.js', '/api/internal/setup']) assert(await access({ kind: 'request', pathname }) === null)
})

test('runtime failure does not block explicit cancellation or closing', async () => {
  const access = createSetupAccess(async () => ({ ready: false }))
  for (const [filename, name] of [['src/lib/workspaces/api.ts', 'closeWorkspace'], ['src/lib/agents/api.ts', 'stopAgentSession'], ['src/lib/agents/api.ts', 'cancelQueuedAgentMessage']]) assert(await access({ kind: 'serverFn', meta: { filename, name } }) === null)
  assert((await access({ kind: 'serverFn', meta: { filename: 'src/lib/agents/api.ts', name: 'sendAgentMessage' } }))?.status === 428)
})
