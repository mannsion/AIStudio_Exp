import { test } from 'bun:test'
import { contextWindowOf, describeModel, listingPage, maxOutputOf } from '../../src/lib/openai-chat.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
function assertEquals(actual: unknown, expected: unknown) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

test('an OpenAI-shaped listing is read as it is, in one page', () => {
  const page = listingPage({ object: 'list', data: [{ id: 'gpt-6.1-sol', context_length: 400000 }] })
  assertEquals(page, { models: [{ id: 'gpt-6.1-sol', context_length: 400000 }], next: null })
})

test('Google\'s listing keeps only generateContent models, drops models/ and carries the name, limits and next page', () => {
  const page = listingPage({
    models: [
      { name: 'models/gemini-3.8-flash', displayName: 'Gemini 3.8 Flash', inputTokenLimit: 1048576, outputTokenLimit: 65536, supportedGenerationMethods: ['generateContent', 'countTokens', 'createCachedContent'], thinking: true },
      { name: 'models/gemini-embedding-001', displayName: 'Gemini Embedding', inputTokenLimit: 2048, outputTokenLimit: 1, supportedGenerationMethods: ['embedContent'] },
      { name: 'models/gemini-3.1-flash-live-preview', supportedGenerationMethods: ['bidiGenerateContent'] },
      { displayName: 'no name', supportedGenerationMethods: ['generateContent'] },
    ],
    nextPageToken: 'page-2',
  })
  assertEquals(page.next, 'page-2')
  assertEquals(page.models.map((model) => model.id), ['gemini-3.8-flash'])
  const [flash] = page.models
  assert(contextWindowOf(flash) === 1048576 && maxOutputOf(flash) === 65536)
  assert(describeModel(flash)?.startsWith('Gemini 3.8 Flash'))
})

test('a listing of another shape, or none, is empty and has no next page', () => {
  for (const body of [null, 'text', {}, { models: 'x' }, { data: null }]) assertEquals(listingPage(body), { models: [], next: null })
  assertEquals(listingPage({ models: [], nextPageToken: '' }).next, null)
})
