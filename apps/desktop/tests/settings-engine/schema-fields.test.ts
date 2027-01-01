import { test } from 'bun:test'
import * as v from 'valibot'
import { emptyValue, filledValue, isNullable, switchVariant, variantOf } from '../../src/components/settings-engine/schema-fields.ts'
import { createWorkspaceSettingsSchema } from '../../src/lib/settings-engine/schemas.ts'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { TEST_CATALOG, TEST_POLICIES } from '../support/settings.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** The image inference settings of the first image agent: the schema the structured editor reads. */
function imageInference() {
  const schema = createWorkspaceSettingsSchema(TEST_CATALOG, TEST_POLICIES) as unknown as { entries: { agents: { entries: Record<string, { entries: { imageInference: { entries: Record<string, unknown> } } }> } } }
  return Object.values(schema.entries.agents.entries)[0]!.entries.imageInference
}

test('the structured editor knows which values may be none and what a value starts as', () => {
  const inference = imageInference()
  assert(isNullable(inference.entries.lora) && isNullable(inference.entries.clipSkip) && isNullable(inference.entries.vae), 'LoRA, clip skip and VAE may be none')
  assert(!isNullable(inference.entries.engine) && !isNullable(inference.entries.model), 'engine and model may not')
  assert(emptyValue(inference.entries.lora) === null && emptyValue(inference.entries.vae) === '' && emptyValue(inference.entries.clipSkip) === null, 'declared defaults and none come first')
  const lora = filledValue(inference.entries.lora) as { name: string; strength: number }
  assert(lora.name === '' && typeof lora.strength === 'number', JSON.stringify(lora))
  assert(same(filledValue(v.strictObject({ on: v.boolean(), size: v.pipe(v.number(), v.minValue(8)), kind: v.picklist(['a', 'b']) })), { on: false, size: 8, kind: 'a' }))
})

test('switching a variant tag reshapes the object and keeps the values both shapes share', () => {
  const edit = variantOf(imageInference().entries.edit)
  assert(edit && edit.key === 'use' && same(edit.options.map((option) => option.value), ['generation', 'engine']), JSON.stringify(edit?.options.map((option) => option.value)))
  const own = switchVariant({ use: 'generation' }, edit, 'engine')
  assert(own.use === 'engine' && own.engine === engineRegistry(TEST_CATALOG).image[0]!.id && own.model === '' && own.lora === null, JSON.stringify(own))
  const changed = { ...own, model: 'mine.safetensors' }
  assert(same(switchVariant(changed, edit, 'generation'), { use: 'generation' }), 'back to generation drops the engine fields')
  assert(switchVariant(changed, edit, 'engine').model === 'mine.safetensors', 'the same tag keeps every value')
  assert(v.safeParse(imageInference().entries.edit as v.GenericSchema, { ...own, model: 'x.safetensors' }).success, 'the reshaped object is valid once filled')
})
