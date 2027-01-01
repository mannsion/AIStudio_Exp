import { test } from 'bun:test'
import { isSettingsExportErrorCode, SETTINGS_ARCHIVE, SETTINGS_EXPORT_ERRORS } from '../../src/lib/settings-engine/export.ts'
import { StorageLockedError } from '../../src/server/storage/file-store.ts'
import { StorageUnavailableError } from '../../src/server/storage/contract.ts'
import { settingsExportResponse } from '../../src/server/settings-engine/export.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const STORE_ID = 'f4c7959e-fb12-4f38-88c6-ae14a7612178'
const ACTION_URL = 'http://127.0.0.1:3000/_serverFn/export-fixture'

function form(entries: [string, string | Blob][]) {
  const data = new FormData()
  for (const [key, value] of entries) data.append(key, value)
  return data
}

async function assertRedirect(response: Response, code: string, scope = 'global') {
  assert(response.status === 303)
  assert(response.headers.get('cache-control') === 'no-store')
  const target = new URL(response.headers.get('location')!, ACTION_URL)
  assert(target.origin === new URL(ACTION_URL).origin)
  assert(target.pathname === `/settings/${scope}` && target.search === `?exportError=${code}`)
  assert(await response.text() === '', 'Native failure responses contain no private error or workspace data')
}

test('settings native export accepts URL-encoded forms for both scopes and returns the original attachment', async () => {
  for (const scope of ['workspace', 'global'] as const) {
    const params = new URLSearchParams({ scope })
    if (scope === 'workspace') params.set('storeId', STORE_ID)
    const request = new Request(ACTION_URL, { method: 'POST', body: params })
    const attachment = new Response(Uint8Array.of(80, 75, 5, 6), {
      headers: { 'content-type': 'application/zip', 'content-disposition': `attachment; filename="${SETTINGS_ARCHIVE}"`, 'cache-control': 'no-store' },
    })
    let exported = 0
    const response = await settingsExportResponse(await request.formData(), request, async (actualScope, storeId, signal) => {
      assert(actualScope === scope && storeId === (scope === 'workspace' ? STORE_ID : undefined) && signal === request.signal)
      exported++
      return attachment
    })
    assert(response === attachment && exported === 1)
  }
})

test('settings native export rejects missing, duplicate, extra and invalid form inputs before exporting', async () => {
  const request = new Request(ACTION_URL, { method: 'POST' })
  let exported = false
  for (const input of [
    undefined, null, [], {}, { scope: 'unknown' }, { scope: 'workspace', storeId: 'not-a-uuid' }, { scope: 'global', extra: 'PRIVATE_VALUE' },
    form([]), form([['scope', '']]), form([['scope', 'workspace'], ['storeId', 'not-a-uuid']]),
    form([['scope', 'global'], ['scope', 'global']]),
    form([['scope', 'workspace'], ['storeId', STORE_ID], ['storeId', STORE_ID]]),
    form([['scope', 'workspace'], ['storeId', STORE_ID], ['extra', 'PRIVATE_VALUE']]),
    form([['scope', 'workspace'], ['storeId', new Blob([STORE_ID])]]),
  ]) {
    await assertRedirect(await settingsExportResponse(input, request, async () => { exported = true; return new Response() }), 'invalid')
  }
  await assertRedirect(await settingsExportResponse({ scope: 'workspace' }, request, async () => { exported = true; return new Response() }), 'invalid', 'workspace')
  assert(!exported, 'Invalid inputs never access settings')
})

test('settings native export redirects failures using fixed codes without private details', async () => {
  const request = new Request(ACTION_URL, { method: 'POST' })
  for (const scope of ['workspace', 'global'] as const) for (const [error, code] of [
    [new StorageLockedError('PRIVATE_WORKSPACE closed.'), 'locked'],
    [new StorageUnavailableError('/PRIVATE_ENDPOINT', 'PRIVATE_ENDPOINT unavailable.'), 'unavailable'],
    [new Error('PRIVATE_DOCUMENT failed: CREDENTIAL_VALUE'), 'failed'],
    ['PRIVATE_THROWN_VALUE', 'failed'],
  ] as const) {
    const response = await settingsExportResponse({ scope, ...(scope === 'workspace' ? { storeId: STORE_ID } : {}) }, request, async () => { throw error })
    await assertRedirect(response, code, scope)
  }
})

test('settings native export preserves RPC object calls and their original typed failures', async () => {
  const request = new Request(ACTION_URL, { method: 'POST', headers: { 'x-tsr-serverFn': 'true' } })
  const attachment = new Response(Uint8Array.of(80, 75, 5, 6))
  assert(await settingsExportResponse({ scope: 'workspace', storeId: STORE_ID }, request, async (scope, storeId) => {
    assert(scope === 'workspace' && storeId === STORE_ID)
    return attachment
  }) === attachment)
  const unavailable = new StorageUnavailableError('/fixture', 'Fixture unavailable.')
  try {
    await settingsExportResponse({ scope: 'global' }, request, async () => { throw unavailable })
    throw new Error('Expected the original typed failure')
  } catch (error) { assert(error === unavailable) }
  let rejected = false
  let exported = false
  try {
    await settingsExportResponse({ scope: 'workspace', storeId: 'invalid' }, request, async () => { exported = true; return new Response() })
  } catch (error) { rejected = error instanceof Error }
  assert(rejected && !exported)
})

test('settings native export error codes exclude arbitrary and inherited object keys', () => {
  for (const code of ['locked', 'unavailable', 'invalid', 'failed']) assert(isSettingsExportErrorCode(code) && SETTINGS_EXPORT_ERRORS[code].length > 0)
  for (const value of ['', 'constructor', 'toString', '__proto__', 'PRIVATE_VALUE', null, 1, ['locked']]) assert(!isSettingsExportErrorCode(value))
})
