import { test } from 'bun:test'
import { assertEquals, assertNotEquals } from '@weightroom/core/test-assert'
import { weightroomKeys } from '../src/keys.ts'

test('weightroomKeys namespaces every key under "weightroom"', () => {
  assertEquals(weightroomKeys.health()[0], 'weightroom')
  assertEquals(weightroomKeys.model('01J')[0], 'weightroom')
})

test('weightroomKeys.models defaults to an empty-object query so undefined and {} share a cache entry', () => {
  assertEquals(weightroomKeys.models(), weightroomKeys.models({}))
})

test('weightroomKeys.jobs differentiates by filter', () => {
  assertNotEquals(weightroomKeys.jobs({ state: ['running'] }), weightroomKeys.jobs({ state: ['queued'] }))
})

test('weightroomKeys.model and .job key one id each, under the right collection', () => {
  const modelKey = weightroomKeys.model('01J')
  const jobKey = weightroomKeys.job('01J')
  assertEquals(modelKey, ['weightroom', 'model', '01J', {}])
  assertEquals(jobKey, ['weightroom', 'job', '01J'])
})

test('weightroomKeys.search and .sourceModel carry their parameters in the key', () => {
  assertEquals(weightroomKeys.search({ source: 'civitai', q: 'ink' }), ['weightroom', 'search', { source: 'civitai', q: 'ink' }])
  assertEquals(weightroomKeys.sourceModel('hf', 'Qwen/Qwen-Image-2.1'), ['weightroom', 'sourceModel', 'hf', 'Qwen/Qwen-Image-2.1'])
})

test('weightroomKeys.installed lives under the models prefix, so a library change refreshes it with the lists', () => {
  assertEquals([...weightroomKeys.installed().slice(0, 2)], [...weightroomKeys.models().slice(0, 2)] as string[])
  assertEquals(weightroomKeys.resolve('civitai:1@2'), ['weightroom', 'resolve', 'civitai:1@2'])
  assertEquals(weightroomKeys.resolve('hf:a/b@c', ['x.gguf']), ['weightroom', 'resolve', 'hf:a/b@c', ['x.gguf']], 'a file selection is its own preview')
})
