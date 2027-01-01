import { test } from 'bun:test'
import { parseAppSettings } from '../../src/lib/app-settings.ts'
import type { AgentModelFixes } from '../../src/lib/agents/model-check.ts'
import type { PluginSetupStatus } from '../../src/lib/plugins/contracts.ts'
import type { OpenAIChatModel } from '../../src/lib/openai-chat.ts'
import { checkAgentModels, patchAgentModels, type ModelCheckDeps } from '../../src/server/agents/model-check.ts'
import { TEST_APP_SETTINGS, TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

const status = (id: string, enabled: boolean, requiredAgents: string[], requiredProxyAgents: string[] = []) => ({ id, label: id, enabled, requiredAgents, requiredProxyAgents }) as unknown as PluginSetupStatus
type Options = { images?: 'auto' | 'yes' | 'no'; providerOn?: boolean; model?: string; plugin?: boolean }

/** Video › Scratch's agent and the research proxy agent on `openai`, both with `model`. */
function deps(listings: Record<string, OpenAIChatModel[] | Error>, options: Options = {}): ModelCheckDeps {
  const raw = structuredClone(TEST_APP_SETTINGS) as any
  const model = options.model ?? 'gpt-a'
  raw.providers.openai = { ...raw.providers.openai, enabled: options.providerOn ?? true, ...(options.images ? { images: options.images } : {}) }
  raw.agents['video-scratch'] = { ...raw.agents['video-scratch'], provider: 'openai', model }
  raw.proxyAgents.research = { ...raw.proxyAgents.research, provider: 'openai', model }
  const settings = parseAppSettings(raw, TEST_CATALOG, TEST_POLICIES)
  return {
    statuses: async () => [status('video', options.plugin ?? true, ['video-scratch'], ['research']), status('image-edit', false, ['image-edit'])],
    settings: async () => settings,
    catalog: async () => TEST_CATALOG,
    models: async (provider) => {
      const listing = listings[provider]
      if (listing instanceof Error) throw listing
      return listing ?? []
    },
  }
}

test('a saved model the provider no longer lists is stale, with the listing', async () => {
  const check = await checkAgentModels(deps({ openai: [{ id: 'gpt-b' }, { id: 'gpt-c' }] }, { images: 'yes' }))
  assert(check.stale.length === 2, `two agents share the saved model: ${check.stale.length}`)
  assert(check.stale.map((s) => s.scope).sort().join() === 'agent,proxy', 'the agent and the proxy agent are both listed')
  assert(check.stale.every((s) => s.models.join() === 'gpt-b,gpt-c' && s.model === 'gpt-a' && s.provider === 'openai'), 'each carries the listing in order')
  assert(!check.unreachable.length, 'nothing unreachable')
})

test('a listed model is fine', async () => {
  const check = await checkAgentModels(deps({ openai: [{ id: 'gpt-a' }] }, { images: 'yes' }))
  assert(!check.stale.length && !check.vision.length && !check.unreachable.length, 'nothing to report')
})

test('a disabled plugin is ignored', async () => {
  const check = await checkAgentModels(deps({ openai: [{ id: 'gpt-b' }] }, { plugin: false }))
  assert(!check.stale.length, 'the agents of a disabled plugin are not checked')
})

test('a disabled provider is ignored', async () => {
  const check = await checkAgentModels(deps({ openai: [{ id: 'gpt-b' }] }, { providerOn: false }))
  assert(!check.stale.length && !check.unreachable.length, 'plugin setup reports a provider that is off')
})

test('an unreachable provider is reported and its agents are not stale', async () => {
  const check = await checkAgentModels(deps({ openai: new Error('connection refused') }))
  assert(check.unreachable.length === 1 && check.unreachable[0].provider === 'openai', 'reported once')
  assert(check.unreachable[0].error === 'connection refused', 'with its error')
  assert(!check.stale.length, 'unknown, so not stale')
})

test('an empty listing says nothing', async () => {
  const check = await checkAgentModels(deps({ openai: [] }))
  assert(!check.stale.length && !check.vision.length && !check.unreachable.length, 'cannot tell')
})

test('pictures are asked once per provider, only on Automatic and when nothing says', async () => {
  const silent = { openai: [{ id: 'unlisted-model-x' }] }
  const auto = await checkAgentModels(deps(silent, { model: 'unlisted-model-x', images: 'auto' }))
  assert(auto.vision.length === 1 && auto.vision[0].models.join() === 'unlisted-model-x', `one question with the model once: ${JSON.stringify(auto.vision)}`)
  const unset = await checkAgentModels(deps(silent, { model: 'unlisted-model-x' }))
  assert(unset.vision.length === 1, 'unset counts as Automatic')
  const yes = await checkAgentModels(deps(silent, { model: 'unlisted-model-x', images: 'yes' }))
  assert(!yes.vision.length, 'never asked when the user said yes')
  const no = await checkAgentModels(deps(silent, { model: 'unlisted-model-x', images: 'no' }))
  assert(!no.vision.length, 'never asked when the user said no')
  const said = await checkAgentModels(deps({ openai: [{ id: 'unlisted-model-x', input_modalities: ['text', 'image'] }] }, { model: 'unlisted-model-x', images: 'auto' }))
  assert(!said.vision.length, 'not asked when the listing says')
  const renamed = await checkAgentModels(deps({ openai: [{ id: 'unlisted-model-y' }] }, { model: 'unlisted-model-x', images: 'auto' }))
  assert(renamed.stale.length === 2 && renamed.vision.length === 1 && renamed.vision[0].models.join() === 'unlisted-model-y', `asked with the stale agents, about the listed models: ${JSON.stringify(renamed.vision)}`)
})

test('patchAgentModels changes only the targeted fields', () => {
  const raw = structuredClone(TEST_APP_SETTINGS) as any
  const fixes: AgentModelFixes = { agents: [{ scope: 'agent', id: 'video-scratch', model: 'new-model' }, { scope: 'proxy', id: 'research', model: 'other' }], images: [{ provider: 'openai', value: 'yes' }] }
  const patched = patchAgentModels(raw, fixes) as any
  assert(patched !== raw && raw.agents['video-scratch'].model !== 'new-model', 'the input is not mutated')
  assert(patched.agents['video-scratch'].model === 'new-model' && patched.proxyAgents.research.model === 'other' && patched.providers.openai.images === 'yes', 'targets changed')
  const expected = structuredClone(raw)
  expected.agents['video-scratch'].model = 'new-model'
  expected.proxyAgents.research.model = 'other'
  expected.providers.openai.images = 'yes'
  assert(JSON.stringify(patched) === JSON.stringify(expected), 'nothing else added, removed or reordered')
})

test('patchAgentModels refuses an unknown agent or provider', () => {
  const raw = structuredClone(TEST_APP_SETTINGS)
  let message = ''
  try { patchAgentModels(raw, { agents: [{ scope: 'agent', id: 'nope', model: 'x' }], images: [] }) } catch (error) { message = (error as Error).message }
  assert(message.includes('nope'), `readable error: ${message}`)
  message = ''
  try { patchAgentModels(raw, { agents: [], images: [{ provider: 'nope', value: 'no' }] }) } catch (error) { message = (error as Error).message }
  assert(message.includes('nope'), `readable error: ${message}`)
})

test('checkAgentModels and patchAgentModels support custom providers', async () => {
  const raw = structuredClone(TEST_APP_SETTINGS) as any
  raw.customProviders = [{
    id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
    apiKey: 'optional', models: 'typed', modelIds: ['local-model'],
    enabled: true, parallel: true, maxParallel: 2,
  }]
  raw.agents['video-scratch'] = { ...raw.agents['video-scratch'], provider: 'custom-local', model: 'local-model' }
  const settings = parseAppSettings(raw, TEST_CATALOG, TEST_POLICIES)
  const check = await checkAgentModels({
    statuses: async () => [status('video', true, ['video-scratch'])],
    settings: async () => settings,
    catalog: async () => TEST_CATALOG,
    models: async () => [{ id: 'local-model' }],
  })
  assert(!check.stale.length && check.vision.length === 1 && check.vision[0].provider === 'custom-local' && check.vision[0].providerLabel === 'Local Server')
  const patched = patchAgentModels(settings, { agents: [], images: [{ provider: 'custom-local', value: 'yes' }] })
  assert(patched.customProviders?.[0]?.images === 'yes', 'custom provider images flag updated')
})

test('checkAgentModels recognizes llama-swap aliases on llm-gate so aliased models are not flagged stale', async () => {
  const raw = structuredClone(TEST_APP_SETTINGS) as any
  raw.providers['llm-gate'] = { ...raw.providers['llm-gate'], enabled: true }
  raw.agents['video-scratch'] = { ...raw.agents['video-scratch'], provider: 'llm-gate', model: 'ds' }
  const settings = parseAppSettings(raw, TEST_CATALOG, TEST_POLICIES)
  const check = await checkAgentModels({
    statuses: async () => [status('video', true, ['video-scratch'])],
    settings: async () => settings,
    catalog: async () => TEST_CATALOG,
    models: async () => [{ id: 'deepseek-v4.1-flash-1214-unc', capabilities: { vision: true }, meta: { llamaswap: { aliases: ['ds'] } } }],
  })
  assert(!check.stale.length && !check.vision.length && !check.unreachable.length, JSON.stringify(check))
})
