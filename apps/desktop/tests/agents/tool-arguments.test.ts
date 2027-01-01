import { test } from 'bun:test'
import * as v from 'valibot'
import { toJsonSchema } from '../../src/server/agents/json-schema'
import { coerceToolArguments, toolArgumentError } from '../../src/server/agents/tool-arguments'

function assertEquals(actual: unknown, expected: unknown) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(`Expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}
function assertStringIncludes(actual: string, part: string) {
  if (!actual.includes(part)) throw new Error(`Expected "${actual}" to include "${part}"`)
}

const schema = v.object({
  shot: v.pipe(v.number(), v.integer(), v.minValue(1)),
  frame: v.optional(v.picklist(['start', 'end'])),
  flag: v.optional(v.boolean()),
  names: v.optional(v.array(v.string())),
  steps: v.nullable(v.number()),
  pick: v.optional(v.union([v.picklist(['auto', 'max']), v.number()])),
  note: v.optional(v.string()),
})

test('schema: optional/nullable become the plain type, unions one string', () => {
  const json = toJsonSchema(schema) as { properties: Record<string, Record<string, unknown>>; required: string[] }
  assertEquals(json.required, ['shot'])
  assertEquals(json.properties.frame.type, 'string')
  assertEquals(json.properties.frame.enum, ['start', 'end'])
  assertEquals(json.properties.steps.type, 'number')
  assertEquals(json.properties.pick.type, 'string')
  assertStringIncludes(String(json.properties.pick.description), 'or a number')
  assertEquals(JSON.stringify(json).includes('anyOf'), false)
  assertEquals(toJsonSchema(v.union([v.literal('a'), v.picklist(['b'])])), { type: 'string', enum: ['a', 'b'] })
})

test('schema: a record is an object of typed values, a tuple a list of its length; nothing is left without a type', () => {
  assertEquals(toJsonSchema(v.record(v.string(), v.nullable(v.number()))), { type: 'object', additionalProperties: { type: 'number', description: 'Omit for none.' } })
  assertEquals(toJsonSchema(v.tuple([v.number(), v.number(), v.number()])), { type: 'array', items: { type: 'number' }, minItems: 3, maxItems: 3 })
  assertEquals(toJsonSchema(v.tuple([v.string(), v.number()])), { type: 'array', items: { anyOf: [{ type: 'string' }, { type: 'number' }] }, minItems: 2, maxItems: 2 })
})

test('coercion: text becomes what the schema wants', () => {
  const out = coerceToolArguments(schema, { shot: ' 3 ', flag: 'True', names: 'Pilot, Hangar', steps: 'null', pick: '8', frame: '', note: 'x' })
  assertEquals(out, { shot: 3, flag: true, names: ['Pilot', 'Hangar'], steps: null, pick: 8, note: 'x' })
  assertEquals(coerceToolArguments(schema, { shot: 1, names: '["a","b"]', frame: '\nend\n', pick: 'max' }), { shot: 1, names: ['a', 'b'], frame: 'end', pick: 'max', steps: null })
})

test('coercion: valid values are untouched', () => {
  const args = { shot: 2, note: 'null', steps: null }
  assertEquals(coerceToolArguments(schema, args), args)
})

test('errors name parameter, got, wants and the example', () => {
  const bad = { shot: 0, frame: 'middle' }
  const parsed = v.safeParse(schema, coerceToolArguments(schema, bad))
  if (parsed.success) throw new Error('should fail')
  const text = toolArgumentError('set_frame', 'Sets a frame. Example: set_frame(shot=3, frame="start")', parsed.issues)
  assertStringIncludes(text, 'shot: got 0')
  assertStringIncludes(text, 'frame: got "middle"')
  assertStringIncludes(text, '"start"')
  assertStringIncludes(text, 'Example: set_frame(shot=3')
})

test('a list sent as JSON text is read leniently, and text that is not JSON is said to be so instead of split at its commas', () => {
  const people = v.object({ people: v.array(v.object({ name: v.string(), note: v.string() })) })
  // raw line breaks inside its strings and a trailing comma: read as the list
  const lenient = coerceToolArguments(people, { people: '[{"name": "Mara", "note": "tired\nand wet"},]' })
  assertEquals(lenient, { people: [{ name: 'Mara', note: 'tired\nand wet' }] })
  // cut off: refused with the parser's words, never split into nonsense items
  const broken = { people: '[{"name": "Mara", "note": "tired, wet"' }
  const parsed = v.safeParse(people, coerceToolArguments(people, broken))
  if (parsed.success) throw new Error('should fail')
  const text = toolArgumentError('write', 'Writes. Example: write(people=[{name:"Mara", note:"..."}])', parsed.issues)
  assertStringIncludes(text, 'people: was sent as text that is not valid JSON')
  assertStringIncludes(text, 'Send the list itself')
})

test('a stray field deep in a long call is left out with a note, not a refusal', async () => {
  const { toolInput } = await import('../../src/server/agents/tool-arguments')
  const input = v.strictObject({ scenes: v.array(v.strictObject({ title: v.string(), shots: v.array(v.strictObject({ seconds: v.number() })) })) })
  const read = await toolInput({ name: 'write', description: 'Writes. Example: write(scenes=[])', input }, { scenes: [{ title: 'A', note: 'x', shots: [{ seconds: '5', time_passed: true }] }] })
  if (!read.ok) throw new Error(read.error)
  assertEquals(read.data, { scenes: [{ title: 'A', shots: [{ seconds: 5 }] }] })
  assertStringIncludes(read.notes.join(' '), 'scenes.0.shots.0.time_passed is not a field there')
  assertStringIncludes(read.notes.join(' '), 'scenes.0.note is not a field there')
})

test('JSON text a model got wrong is mended: a quote inside words, a missing opening brace, bare keys, an extra closer', async () => {
  const { looseJson } = await import('../../src/server/agents/tool-arguments')
  assertEquals(looseJson('[{"text": "Lena whispers "Bedroom." against his mouth", "seconds": 5}]'), { ok: true, value: [{ text: 'Lena whispers "Bedroom." against his mouth', seconds: 5 }] })
  assertEquals(looseJson('["name": "Lena", "age": 29}, {"name": "Marco"}]'), { ok: true, value: [{ name: 'Lena', age: 29 }, { name: 'Marco' }] })
  assertEquals(looseJson("[{name: \"June\", kind: 'character'}]"), { ok: true, value: [{ name: 'June', kind: 'character' }] })
  assertEquals(looseJson('[{"a": [1, 2]}]}]'), { ok: true, value: [{ a: [1, 2] }] })
  // cut off before its end: never mended, so nothing is lost without a word
  assertEquals(looseJson('[{"a": 1}, {"b": 2').ok, false)
})
