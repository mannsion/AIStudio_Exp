import { test } from 'bun:test'
import { QueryClient, QueryObserver } from '@tanstack/react-query'
import { createStorageAccess, rejectStorageFunction } from '../../src/server/global-store/access.ts'
import { startupStatusQuery } from '../../src/lib/startup/api.ts'
import { startInstance } from '../../src/start.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const ENTRY_FILE = 'src/lib/storage/api.ts'
const down = async () => ({ ok: false as const, path: '/mnt/offline/aistudio' })

test('storage access permits only the check and root functions from the exact compiler module while storage is unavailable', async () => {
  let calls = 0
  const guard = createStorageAccess({ check: async () => { calls++; throw new Error('fixture private failure') }, invalidate: () => { calls++ } })
  for (const name of ['getStorageCheck', 'setStorageRoot']) {
    for (const filename of [ENTRY_FILE, ENTRY_FILE.replaceAll('/', '\\')]) {
      assert(await guard({ kind: 'serverFn', meta: { name, filename } }) === null)
    }
  }
  assert(calls === 0, 'Storage entry points must not require usable storage')
  for (const meta of [
    undefined, {}, { name: 'getStorageCheck' }, { filename: ENTRY_FILE },
    { name: 'getStorageCheck', filename: 'src/lib/workspaces/api.ts' },
    { name: 'setStorageRoot', filename: `untrusted/${ENTRY_FILE}` },
    { name: 'setStorageRoot', filename: 'src/otherlib/storage/api.ts' },
    { name: 'setStorageRoot', filename: `${ENTRY_FILE}.backup` },
    { name: 'setStorageRoot', filename: 'src/lib/storage/../storage/api.ts' },
    { name: 'prepareGlobalSettings', filename: 'src/lib/global-settings/api.ts' },
    { name: 'exportSettings', filename: 'src/lib/settings-engine/api.ts' },
  ]) {
    assert((await guard({ kind: 'serverFn', meta }))?.status === 503, 'Other functions cannot impersonate storage entry points')
  }
})

test('storage access leaves router HTML and assets available for the storage UI without touching storage', async () => {
  let calls = 0
  const guard = createStorageAccess({ check: async () => { calls++; return { ok: false, path: '/x' } }, invalidate: () => { calls++ } })
  for (const pathname of ['/', '/settings/global', '/characters', '/images/private-id', '/assets/index.js', '/favicon.svg', '/apiary', '/api/events']) {
    assert(await guard({ kind: 'request', pathname }) === null)
  }
  assert(calls === 0)
})

test('bootstrap health is readable before storage without granting lifecycle or settings access', async () => {
  let reads = 0
  const guard = createStorageAccess({ check: async () => { reads++; throw new Error('offline') }, invalidate() {} })
  for (const filename of ['src/lib/startup/api.ts', 'src\\lib\\startup\\api.ts']) {
    assert(await guard({ kind: 'serverFn', meta: { name: 'getStartupStatus', filename } }) === null)
  }
  assert(reads === 0, 'Foundation health must not depend on storage')
  for (const meta of [
    { name: 'getStartupStatus', filename: 'src/lib/setup/api.ts' },
    { name: 'startBootstrapServices', filename: 'src/lib/startup/api.ts' },
    { name: 'configureSetupService', filename: 'src/lib/startup/api.ts' },
  ]) assert((await guard({ kind: 'serverFn', meta }))?.status === 503)
})

test('storage access protects every data API path and all server functions while unavailable and invalidates cached settings', async () => {
  let calls = 0
  let invalidations = 0
  const guard = createStorageAccess({ check: async () => { calls++; return down() }, invalidate: () => { invalidations++ } })
  const targets = [
    ...['/api', '/api/workspace/files', '/api/images/session/image', '/api/heroes/hero/images/step', '/API/images/id', '/%61pi/images/id', '//api/images/id', '/api%2Fimages/id', '/ignored/../api/images/id'].map((pathname) => ({ kind: 'request' as const, pathname })),
    { kind: 'serverFn' as const, meta: { name: 'getAppSettings', filename: 'src/lib/app-settings.ts' } },
    { kind: 'serverFn' as const },
  ]
  for (const target of targets) {
    const response = await guard(target)
    assert(response?.status === 503)
    assert(response.headers.get('cache-control') === 'no-store')
    assert(response.headers.get('x-content-type-options') === 'nosniff')
    assert(await response.text() === 'Storage is unavailable: /mnt/offline/aistudio')
  }
  assert(calls === targets.length && invalidations === targets.length)
})

test('storage access denies a failing or invalid check without exposing errors and rechecks once storage returns', async () => {
  let status: 'offline' | 'invalid' | 'down' | 'open' = 'offline'
  let invalidations = 0
  const guard = createStorageAccess({
    check: async () => {
      if (status === 'offline') throw new Error('PRIVATE_PATH and PRIVATE_DETAIL')
      if (status === 'invalid') return {} as { ok: boolean; path: string }
      return status === 'down' ? down() : { ok: true as const }
    },
    invalidate: () => { invalidations++ },
  })
  const target = { kind: 'serverFn' as const, meta: { name: 'readSecrets', filename: 'src/lib/secrets.ts' } }
  for (const state of ['offline', 'invalid'] as const) {
    status = state
    const response = await guard(target)
    assert(response?.status === 503 && response.headers.get('cache-control') === 'no-store')
    assert(await response.text() === 'Storage is unavailable.')
  }
  status = 'down'
  assert((await guard(target))?.status === 503)
  status = 'open'
  assert(await guard(target) === null)
  assert(invalidations === 3)
  const brokenInvalidation = createStorageAccess({ check: down, invalidate: () => { throw new Error('PRIVATE_CACHE_DETAIL') } })
  assert((await brokenInvalidation(target))?.status === 503, 'A cache invalidation failure cannot allow the protected operation')
})

test('storage access uses separate request and function middleware so trusted function metadata exists', async () => {
  const options = await startInstance.getOptions()
  // same build, tab session, workspace lock, infrastructure namespaces, CSRF, then the storage guard last
  assert(options.requestMiddleware?.length === 6 && options.functionMiddleware?.length === 1)
  const requestGuard = options.requestMiddleware[5].options.server!
  const functionGuard = options.functionMiddleware[0].options.server!
  let continued = 0
  const next = async () => { continued++; return { context: {}, sendContext: {} } }
  await requestGuard({ request: new Request('http://localhost/_serverFn/fixture'), pathname: '/_serverFn/fixture', handlerType: 'serverFn', context: {}, next } as never)
  await requestGuard({ request: new Request('http://localhost/'), pathname: '/', handlerType: 'router', context: {}, next } as never)
  await functionGuard({ serverFnMeta: { id: 'fixture', name: 'getStorageCheck', filename: ENTRY_FILE }, next } as never)
  assert(continued === 3, 'Pre-metadata requests and the actual storage entry point reach their correct next phase')
})

test('storage access RPC denials are safe serialized errors instead of successful Response-shaped query data', () => {
  let actualStatus = 200
  const headers = new Headers()
  let failure: unknown
  try {
    rejectStorageFunction(new Response('PRIVATE_FAILURE_DETAIL', { status: 503 }), new Request('http://localhost/_serverFn/fixture', {
      method: 'POST', headers: { 'x-tsr-serverFn': 'true' },
    }), { setStatus: (value) => { actualStatus = value }, setHeader: (name, value) => headers.set(name, value) })
  } catch (error) { failure = error }
  assert(failure instanceof Error && !(failure instanceof Response), 'TanStack must serialize and reject the error, not return a raw Response as query data')
  assert(actualStatus === 503 && headers.get('cache-control') === 'no-store')
  assert(failure.name === 'StorageUnavailableError' && !failure.message.includes('PRIVATE_FAILURE_DETAIL'))
})

test('storage access native download denials redirect only to the same-origin start screen', async () => {
  let failure: unknown
  const request = new Request('http://localhost/_serverFn/fixture', { method: 'POST' })
  try {
    rejectStorageFunction(new Response('PRIVATE_FAILURE_DETAIL', { status: 503 }), request, { setStatus: () => {}, setHeader: () => {} })
  } catch (error) { failure = error }
  assert(failure instanceof Response && failure.status === 303)
  assert(failure.headers.get('location') === '/' && failure.headers.get('cache-control') === 'no-store')
  assert(new URL(failure.headers.get('location')!, request.url).origin === new URL(request.url).origin)
  assert(await failure.text() === '')
})

test('foundation transport errors remain settled across refetches with an explicit unready initial snapshot', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } })
  const observer = new QueryObserver(client, { ...startupStatusQuery, enabled: false, queryFn: async () => { throw new Error('Connection refused') } })
  const states: string[] = []
  const unsubscribe = observer.subscribe((result) => { states.push(result.status); assert(!result.data?.ready) })
  try {
    await observer.refetch()
    assert(observer.getCurrentResult().isError)
    const settled = states.length
    await observer.refetch()
    assert(states.slice(settled).every((state) => state === 'error'), 'a background retry does not change the failed foundation screen back to pending')
  } finally { unsubscribe(); observer.destroy(); client.clear() }
})
