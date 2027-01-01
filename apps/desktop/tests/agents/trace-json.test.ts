import { test } from 'bun:test'
import { parseTraceJson } from '../../src/lib/agents/trace-json.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('a shortened tool result is read up to its last complete item; whole JSON and plain text pass as they are', () => {
  const full = JSON.stringify({ in_use: { engine: 'krea2' }, engines: [{ id: 'qwen', models: [{ name: 'a, b' }, { name: 'c' }] }, { id: 'sdxl', models: [{ name: 'd' }] }] })
  assert(JSON.stringify(parseTraceJson(full)) === JSON.stringify({ value: JSON.parse(full), clipped: false }))
  const cut = `${full.slice(0, full.indexOf('"sdxl"') + 12)}…`
  const read = parseTraceJson(cut)
  const value = read.value as { in_use: { engine: string }; engines: { id: string }[] }
  assert(read.clipped && value.in_use.engine === 'krea2' && value.engines.length >= 1 && value.engines[0].id === 'qwen', JSON.stringify(read))
  // a comma inside a string is not a boundary
  const inString = parseTraceJson('{"a":"x, y","b":"long text that was cut…')
  assert(JSON.stringify(inString.value) === '{"a":"x, y"}', JSON.stringify(inString))
  assert(parseTraceJson('plain text').value === undefined && !parseTraceJson('plain text').clipped)
  assert(parseTraceJson('{"a…').value === undefined && parseTraceJson('{"a…').clipped)
})
