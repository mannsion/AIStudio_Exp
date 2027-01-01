import { test } from 'bun:test'
import { repairArguments, toolCallsInReasoning } from '../server/agents/arguments.ts'

function assertEquals(actual: unknown, expected: unknown) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`)
}

const schema = {
  type: 'object',
  properties: { query: { type: 'string' }, limit: { type: 'number' }, sort: { type: 'string' }, nsfw: { type: 'boolean' }, tags: { type: 'array' } },
}

test('leaked parameter markup is split back into the parameters the model meant', () => {
  assertEquals(repairArguments({ limit: '12 <parameter name="query">cinematic' }, schema), { limit: 12, query: 'cinematic' })
  assertEquals(repairArguments({ limit: '12 <parameter name="sort">Highest Rated</parameter>' }, schema), { limit: 12, sort: 'Highest Rated' })
  assertEquals(repairArguments({ query: 'neon\n</parameter>\n<parameter=limit>\n8\n</parameter>\n</function>' }, schema), { query: 'neon', limit: 8 })
  // a parameter the model also passed properly keeps its own value
  assertEquals(repairArguments({ query: 'rain', limit: '5 <parameter name="query">other' }, schema), { query: 'rain', limit: 5 })
})

test('scalars written as text follow the schema; everything else passes unchanged', () => {
  assertEquals(repairArguments({ limit: ' 7 ', nsfw: 'false', query: '12' }, schema), { limit: 7, nsfw: false, query: '12' })
  assertEquals(repairArguments({ nsfw: 'True' }, schema), { nsfw: true })
  assertEquals(repairArguments({ limit: 'many', tags: ['a'], unknown: '3' }, schema), { limit: 'many', tags: ['a'], unknown: '3' })
  assertEquals(repairArguments({ query: 'a <b>tag</b> stays' }, schema), { query: 'a <b>tag</b> stays' })
  assertEquals(repairArguments('not an object', schema), 'not an object')
})

test('a tool call written in the reasoning is read back for known tools', () => {
  const reasoning = 'I will drop the LoRA.\n\n<tool_call>\n<function=configure_images>\n<parameter=engine>\nkrea2\n</parameter>\n<parameter=lora>\nnull\n</parameter>\n<parameter=steps>\n8\n</parameter>\n</function>\n</tool_call>'
  assertEquals(toolCallsInReasoning(reasoning, (name) => name === 'configure_images'), [{ name: 'configure_images', arguments: { engine: 'krea2', lora: null, steps: '8' } }])
  assertEquals(toolCallsInReasoning(reasoning, () => false), [])
  assertEquals(toolCallsInReasoning('<tool_call>\n<function=configure_images>\n<parameter=engine>\nkre', () => true), [])
})

test('an empty value for an optional parameter that is not text means the model left it out; a required one stays for validation', () => {
  const schema = { type: 'object', properties: { prompt: { type: 'string' }, knowledge: { type: 'boolean' }, count: { type: 'integer' } }, required: ['prompt', 'count'] }
  const repaired = repairArguments({ prompt: '', knowledge: '', count: '' }, schema) as Record<string, unknown>
  assertEquals(repaired, { prompt: '', count: '' })
})
