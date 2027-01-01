import { test } from 'bun:test'
import { catalogImageInput, providerModels } from '../../src/server/providers/models.ts'
import { imageInputOf } from '../../src/lib/openai-chat.ts'
import { resolveAgentModel, type ModelDeps } from '../../src/server/agents/model.ts'
import { TEST_APP_SETTINGS, TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('catalogImageInput reads the exact model id from pi-ai\'s built-in catalogs', async () => {
  assert((await catalogImageInput('openai', 'gpt-4o')) === true)
  assert((await catalogImageInput('openai', 'gpt-4')) === false)
  assert((await catalogImageInput('xai', 'grok-4.7')) !== undefined)
})

test('catalogImageInput is undefined for an unknown provider catalog or an unknown model id', async () => {
  assert((await catalogImageInput('not-a-real-catalog', 'gpt-4o')) === undefined)
  assert((await catalogImageInput(undefined, 'gpt-4o')) === undefined)
  assert((await catalogImageInput('openai', 'not-a-real-model')) === undefined)
})

test('sign-in catalog models (Codex) carry input modalities so imageInputOf reports images', async () => {
  const models = await providerModels('openai', {
    settings: async () => ({ ...TEST_APP_SETTINGS, providers: { ...TEST_APP_SETTINGS.providers, openai: { ...TEST_APP_SETTINGS.providers.openai, auth: 'sign-in' } } }),
    catalog: async () => TEST_CATALOG,
    proxy: { listModels: async () => { throw new Error('sign-in models must come from the catalog, not the listing') }, chatCompletion: async () => { throw new Error('unused') } } as never,
  })
  const vision = models.find((model) => model.id === 'gpt-6-astra')!
  assert(imageInputOf(vision) === true)
  // every model of the sign-in's catalog says what it reads, the newest included
  assert(models.length > 0 && models.every((model) => imageInputOf(model) !== undefined))
  assert(models.some((model) => model.id === 'gpt-6.1-sol'), 'the ChatGPT sign-in lists GPT-6.1 Sol')
})

function depsWithListing(listing: unknown[], provider = 'openai'): ModelDeps {
  const settings = { ...TEST_APP_SETTINGS, providers: { ...TEST_APP_SETTINGS.providers, [provider]: { ...TEST_APP_SETTINGS.providers[provider], enabled: true } } }
  return {
    settings: async () => settings,
    catalog: async () => TEST_CATALOG,
    policies: async () => TEST_POLICIES,
    proxy: { listModels: async () => listing, chatCompletion: async () => { throw new Error('unused') } } as never,
  }
}

test('limitsFor: an explicit listing signal (true or false) wins over the provider catalog fallback', async () => {
  // These model ids are not in the openai catalog at all, so an explicit listing signal is the only source.
  const trueWins = await resolveAgentModel({ provider: 'openai', model: 'listing-signals-true' }, 'agent', depsWithListing([{ id: 'listing-signals-true', input_modalities: ['text', 'image'] }]))
  assert(trueWins.images === true)
  const falseWins = await resolveAgentModel({ provider: 'openai', model: 'listing-signals-false' }, 'agent', depsWithListing([{ id: 'listing-signals-false', input_modalities: ['text'] }]))
  assert(falseWins.images === false)
})

test('limitsFor: a silent listing falls back to the provider\'s modelCatalog by exact model id', async () => {
  const withImages = await resolveAgentModel({ provider: 'openai', model: 'gpt-4o' }, 'agent', depsWithListing([{ id: 'gpt-4o' }]))
  assert(withImages.images === true)
  const withoutImages = await resolveAgentModel({ provider: 'openai', model: 'gpt-4' }, 'agent', depsWithListing([{ id: 'gpt-4' }]))
  assert(withoutImages.images === false)
})

test('limitsFor: an unknown model id in a known catalog, or a provider with no modelCatalog, reports no images', async () => {
  const unknownModel = await resolveAgentModel({ provider: 'openai', model: 'not-a-real-model' }, 'agent', depsWithListing([{ id: 'not-a-real-model' }]))
  assert(unknownModel.images === false)
  const noCatalogProvider = await resolveAgentModel({ provider: 'venice', model: 'llama-3.3-70b' }, 'agent', depsWithListing([{ id: 'llama-3.3-70b' }], 'venice'))
  assert(noCatalogProvider.images === false)
})
