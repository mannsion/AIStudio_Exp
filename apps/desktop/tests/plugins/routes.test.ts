import { test } from 'bun:test'
import { matchPluginRoute, validatePluginClientRoutes } from '../../src/lib/plugins/routes.ts'
import { pluginManifests } from '../../src/plugins/registry/manifests.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function rejects(operation: () => void, text: string) { try { operation() } catch (error) { assert(String(error).includes(text), String(error)); return }; throw new Error('Expected rejection') }
const manifests = pluginManifests.slice(0, 1)
const owner = manifests[0]
const path = owner.basePath
const module = (paths = [path]) => ({ id: owner.id, routes: paths.map((path) => ({ path })) })
const validate = (paths: string[]) => validatePluginClientRoutes(manifests, [module(paths)])

test('client registrations match installed owners exactly and cannot claim another route namespace', () => {
  validate([path, `${path}/items/$itemId`])
  rejects(() => validatePluginClientRoutes(manifests, []), 'Missing')
  rejects(() => validatePluginClientRoutes(manifests, [module(), module()]), 'duplicate')
  rejects(() => validatePluginClientRoutes(manifests, [{ id: 'unknown', routes: [] }]), 'Unknown')
  for (const invalid of ['/settings/global', `${path}-other`, '/api/private', `${path}/../settings`, `${path}/%2e%2e/settings`, `${path}//items`, `${path}/items/`, `${path}/items?search=one`, `${path}/items#one`]) rejects(() => validate([invalid]), invalid.startsWith(`${path}/`) ? 'pattern' : 'own')
})

test('route parameters are unique named segments and equivalent or ambiguous patterns fail registration', () => {
  for (const invalid of [`${path}/$`, `${path}/$1`, `${path}/$__proto__`, `${path}/$item-id`, `${path}/$item/$item`]) rejects(() => validate([invalid]), 'parameter')
  rejects(() => validate([`${path}/items/$id`, `${path}/items/$name`]), 'ambiguous')
  rejects(() => validate([path, path]), 'Duplicate')
  rejects(() => validate([`${path}/$item/edit`, `${path}/new/$action`]), 'ambiguous')
  rejects(() => validate([`${path}/items/$id`, `${path}/items/new`]), 'shadowed')
  validate([`${path}/items/new`, `${path}/items/$id`])
  validate([`${path}/new/details`, `${path}/$id/details`, `${path}/$id/$tab`])
})

test('named route matching decodes one safe segment without admitting empty or encoded separators', () => {
  const pattern = `${path}/$item`
  assert(matchPluginRoute(pattern, `${path}/hello%20world`)?.item === 'hello world')
  assert(matchPluginRoute(pattern, `${path}/hello/`)?.item === 'hello')
  for (const suffix of ['', '%2foutside', '%5coutside', '%00', '%7f', '%2e', '%2e%2e', '%ZZ', 'one/two']) assert(matchPluginRoute(pattern, `${path}/${suffix}`) === null)
})
