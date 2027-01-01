import { test } from 'bun:test'
import { engineRegistry } from '../../src/lib/engines/index.ts'
import { TEST_CATALOG } from '../support/settings.ts'
import { defaultInference } from '../support/agent-docs.ts'
import { helperOf, planHelperEdit } from '../../src/lib/image-inference/helpers.ts'
import type { LoraEntry } from '../../src/lib/image-inference/loras.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const engine = engineRegistry(TEST_CATALOG).imageEngine('qwen-image')
const anyAngle = helperOf(engine, 'mannequin-angle')!
const poseStudio = helperOf(engine, 'pose-transfer')!
const base = { seed: 3, keepFrame: false }
const lorasOf = (parameters: Record<string, unknown>) => parameters.loras as LoraEntry[]

test('helperOf finds an engine\'s helper by purpose, else null', () => {
  assert(anyAngle?.id === 'any-angle' && poseStudio?.id === 'pose-studio')
  assert(helperOf({ helpers: [] }, 'angle') === null && helperOf({}, 'angle') === null)
})

test('AnyAngle edits the source and takes the mannequin as the reference', () => {
  const run = planHelperEdit(defaultInference(), { ...base, helper: anyAngle, pictures: { source: 'hero.png', mannequin: 'guide.png' } })
  assert(run.image === 'hero.png' && run.reference === 'guide.png', `${run.image} ${run.reference}`)
  assert(run.prompt.includes('Change the camera angle from <image2> to <image1>.'), run.prompt)
})

test('PoseStudio takes the pictures the other way round', () => {
  const run = planHelperEdit(defaultInference(), { ...base, helper: poseStudio, pictures: { source: 'hero.png', mannequin: 'guide.png' } })
  assert(run.image === 'guide.png' && run.reference === 'hero.png', `${run.image} ${run.reference}`)
})

test('the helper\'s LoRA is appended once, after the run\'s own, with 20 steps and CFG 3', () => {
  const run = planHelperEdit(defaultInference(), { ...base, helper: anyAngle, pictures: { source: 'a.png', mannequin: 'b.png' } })
  const loras = lorasOf(run.parameters)
  assert(loras.filter((entry) => entry.name === anyAngle.lora.name).length === 1 && loras.at(-1)!.name === anyAngle.lora.name, JSON.stringify(loras))
  assert(loras.at(-1)!.strength === anyAngle.lora.strength)
  assert(run.parameters.steps === 20 && run.parameters.cfg === 3, JSON.stringify(run.parameters))
})

test('extra words follow the helper\'s', () => {
  const run = planHelperEdit(defaultInference(), { ...base, helper: anyAngle, pictures: { source: 'a.png', mannequin: 'b.png' }, extraWords: 'Keep her clothes.' })
  const at = run.prompt.indexOf('to <image1>.')
  assert(at >= 0 && run.prompt.indexOf('Keep her clothes.') > at, run.prompt)
})

test('a two-picture helper without its mannequin is refused', () => {
  try { planHelperEdit(defaultInference(), { ...base, helper: anyAngle, pictures: { source: 'a.png' } }) } catch (error) {
    assert(error instanceof Error && error.message.includes('mannequin'), String(error))
    return
  }
  throw new Error('Expected a refusal')
})
