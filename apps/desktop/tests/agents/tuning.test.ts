import { test } from 'bun:test'
import { catalogLevels, clampEffort } from '../../src/lib/agents/tuning.ts'
import { modelTuning, sentTuning } from '../../src/server/agents/tuning.ts'
import type { AppSettings } from '../../src/lib/app-settings.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const same = (a: unknown, b: unknown, message: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} !== ${JSON.stringify(b)}`)

const settings = (auth: Record<string, 'api-key' | 'sign-in'> = {}) => ({
  providers: Object.fromEntries(['openai', 'xai', 'google'].map((id) => [id, { enabled: true, auth: auth[id] ?? 'api-key' }])),
  customProviders: [{
    id: 'custom-local', label: 'Local Server', baseUrl: 'http://local.fixture:8000/v1', runtimeApi: 'openai-completions',
    apiKey: 'optional', models: 'typed', modelIds: ['local-model'],
    modelContexts: { 'local-model': 524288 }, reasoning: true,
    enabled: true, parallel: true, maxParallel: 2,
  }],
}) as unknown as AppSettings
const deps = (auth?: Record<string, 'api-key' | 'sign-in'>) => ({ settings: async () => settings(auth), catalog: async () => TEST_CATALOG, policies: async () => TEST_POLICIES })

test('a level the model lacks runs as the nearest above it, else below it', () => {
  same(clampEffort(['low', 'medium', 'high', 'xhigh', 'max'], 'minimal'), 'low', 'up')
  same(clampEffort(['off', 'low', 'medium', 'high'], 'max'), 'high', 'down')
  same(clampEffort(['low', 'high'], 'medium'), 'high', 'nearest above first')
  same(clampEffort([], 'high'), null, 'no levels')
  same(catalogLevels({ reasoning: true, thinkingLevelMap: { minimal: null, xhigh: 'xhigh' } }), ['off', 'low', 'medium', 'high', 'xhigh'], 'pi-ai rules: xhigh and max only when named')
  same(catalogLevels({ reasoning: false }), [], 'a model that does not think')
})

test('each model gets its own levels and names from pi-ai\'s catalog, speeds from its provider', async () => {
  const astra = await modelTuning('openai', 'gpt-6-astra', deps())
  same(astra.levels, ['low', 'medium', 'high', 'xhigh', 'max'], 'gpt-6-astra')
  assert(astra.known && astra.contextWindow === 272000, 'its context window')
  same(astra.speeds, ['flex', 'priority'], 'OpenAI speeds')
  const grok = await modelTuning('xai', 'grok-4.3', deps())
  same(grok.levels, ['off', 'low', 'medium', 'high', 'xhigh'], 'Grok 4.3')
  same(grok.names.off, 'none', 'off is the provider\'s none')
  same(grok.speeds, [], 'no speeds on xAI')
  const codex = await modelTuning('openai', 'gpt-6-sol', deps({ openai: 'sign-in' }))
  assert(codex.levels.includes('minimal') && codex.names.minimal === 'low', 'the ChatGPT sign-in reads the Codex catalog')
  const unknown = await modelTuning('openai', 'gpt-6.99-unlisted', deps())
  assert(!unknown.known && unknown.thinks, 'a model the catalog does not know, matched by the provider\'s pattern')
  same(unknown.levels, ['low', 'medium', 'high'], 'assumed levels')
  const gemini = await modelTuning('google', 'gemini-3.8-flash', deps())
  assert(gemini.known && gemini.contextWindow === 1048576 && gemini.maxOutput === 65536, 'Google reads pi-ai\'s Google catalog')
  same(gemini.levels, ['low', 'medium', 'high'], 'Gemini 3.8 Flash')
  const nextGemini = await modelTuning('google', 'gemini-9-flash', deps())
  assert(!nextGemini.known && nextGemini.thinks, 'a Gemini the catalog does not know yet thinks by the provider\'s pattern')
  const custom = await modelTuning('custom-local', 'local-model', deps())
  assert(custom.thinks && custom.contextWindow === 524288, 'a custom reasoning provider picks up its configured context window and thinking levels')
  same(custom.levels, ['low', 'medium', 'high'], 'custom reasoning levels')
})

test('a turn sends the chosen level fitted to the model, else the policy\'s, and a speed only where the provider has it', async () => {
  const astra = await modelTuning('openai', 'gpt-6-astra', deps())
  same(sentTuning(astra, { effort: 'minimal', speed: 'priority' }), { effort: 'low', speed: 'priority' }, 'minimal runs as low')
  same(sentTuning(astra, {}).effort, astra.defaultEffort, 'unset: the policy level')
  const grok = await modelTuning('xai', 'grok-4.3', deps())
  same(sentTuning(grok, { effort: 'max', speed: 'flex' }), { effort: 'xhigh' }, 'max runs as xhigh, the most it has, and the speed is dropped')
})
