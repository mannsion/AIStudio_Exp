import { test } from 'bun:test'
import {
  addBase, addGroup, blendStrengths, flattenLoras, loraListLabel, loraNames, loraSetKey, lorasOfParameters,
  parseShares, removeLora, setStep, stepsFromEntries, treeLabel, withLorasParameters, type LoraStep,
} from '../../src/lib/image-inference/loras.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('lorasOfParameters reads the new loras list, else the legacy single extra_lora, else none', () => {
  assert(JSON.stringify(lorasOfParameters({ loras: [{ name: 'a', strength: 0.8 }] })) === JSON.stringify([{ name: 'a', strength: 0.8 }]))
  assert(JSON.stringify(lorasOfParameters({ extra_lora: 'a.safetensors', extra_lora_strength: 0.6 })) === JSON.stringify([{ name: 'a.safetensors', strength: 0.6 }]))
  assert(JSON.stringify(lorasOfParameters({ extra_lora: 'a.safetensors' })) === JSON.stringify([{ name: 'a.safetensors', strength: 1 }]), 'a missing legacy strength defaults to 1')
  assert(lorasOfParameters({}).length === 0)
  assert(lorasOfParameters({ extra_lora: '' }).length === 0)
})

test('withLorasParameters turns legacy keys into loras and drops them', () => {
  const next = withLorasParameters({ model: 'm.safetensors', extra_lora: 'a.safetensors', extra_lora_strength: 0.7, steps: 20 })
  assert(!('extra_lora' in next) && !('extra_lora_strength' in next))
  assert(JSON.stringify(next.loras) === JSON.stringify([{ name: 'a.safetensors', strength: 0.7 }]))
  assert(next.model === 'm.safetensors' && next.steps === 20)
  const already = withLorasParameters({ loras: [{ name: 'b', strength: 1 }] })
  assert(JSON.stringify(already.loras) === JSON.stringify([{ name: 'b', strength: 1 }]))
})

test('loraSetKey is the sorted, order-independent identity of a stack', () => {
  assert(loraSetKey([{ name: 'b' }, { name: 'a' }]) === 'a+b')
  assert(loraSetKey([{ name: 'a' }, { name: 'b' }]) === loraSetKey([{ name: 'b' }, { name: 'a' }]))
  assert(loraSetKey([]) === '')
})

test('blendStrengths splits a total by a ratio, rounded to 0.01', () => {
  assert(JSON.stringify(blendStrengths(0.5, 1)) === JSON.stringify([0.5, 0.5]))
  assert(JSON.stringify(blendStrengths(0.25, 0.9)) === JSON.stringify([0.23, 0.68]), `got ${JSON.stringify(blendStrengths(0.25, 0.9))}`)
  assert(JSON.stringify(blendStrengths(1, 0.8)) === JSON.stringify([0.8, 0]))
})

test('loraListLabel joins titles or basenames with strengths, empty for none', () => {
  assert(loraListLabel([]) === '')
  assert(loraListLabel([{ name: 'folder/a.safetensors', strength: 0.8 }]) === 'LoRA a.safetensors@0.8')
  assert(loraListLabel([{ name: 'a', strength: 0.8, title: 'Ink style' }, { name: 'b', strength: 0.4 }]) === 'LoRA Ink style@0.8 + b@0.4')
})

test('flattenLoras: a base step keeps its own strength, a group member gets share × the group strength', () => {
  const steps: LoraStep[] = [
    { kind: 'base', name: 'a', strength: 0.8 },
    { kind: 'group', strength: 0.9, members: [{ name: 'b', share: 0.7 }, { name: 'c', share: 0.3 }] },
  ]
  assert(JSON.stringify(flattenLoras(steps)) === JSON.stringify([{ name: 'a', strength: 0.8 }, { name: 'b', strength: 0.63 }, { name: 'c', strength: 0.27 }]), JSON.stringify(flattenLoras(steps)))
  assert(JSON.stringify(flattenLoras([])) === '[]')
})

test('loraNames lists every LoRA in a tree, in order', () => {
  const steps: LoraStep[] = [{ kind: 'base', name: 'a', strength: 0.8 }, { kind: 'group', strength: 0.9, members: [{ name: 'b', share: 0.5 }, { name: 'c', share: 0.5 }] }]
  assert(loraNames(steps).join(',') === 'a,b,c')
  assert(loraNames([]).length === 0)
})

test('treeLabel draws base and group steps, joined with arrows, empty for none', () => {
  const steps: LoraStep[] = [
    { kind: 'base', name: 'a.safetensors', strength: 0.8 },
    { kind: 'group', strength: 0.9, members: [{ name: 'b.safetensors', share: 0.7 }, { name: 'c.safetensors', share: 0.3 }] },
    { kind: 'base', name: 'd.safetensors', strength: 0.5 },
  ]
  assert(treeLabel(steps) === 'base a.safetensors@0.8 → group(b.safetensors 70% + c.safetensors 30%)@0.9 → base d.safetensors@0.5', treeLabel(steps))
  assert(treeLabel([]) === '')
  const titled = treeLabel([{ kind: 'base', name: 'a', strength: 0.8 }], () => 'Ink style')
  assert(titled === 'base Ink style@0.8')
})

test('parseShares normalizes "70,30" or "0.7,0.3" to sum to 1, equal shares for empty text', () => {
  assert(JSON.stringify(parseShares('70,30', 2)) === JSON.stringify([0.7, 0.3]))
  assert(JSON.stringify(parseShares('0.7,0.3', 2)) === JSON.stringify([0.7, 0.3]))
  assert(JSON.stringify(parseShares('', 2)) === JSON.stringify([0.5, 0.5]))
  assert(JSON.stringify(parseShares('', 4)) === JSON.stringify([0.25, 0.25, 0.25, 0.25]))
  assert(JSON.stringify(parseShares('1,1,2', 3)) === JSON.stringify([0.25, 0.25, 0.5]))
})

test('addBase/addGroup insert at a 1-based position (end when omitted) and reject duplicate names', () => {
  let steps: LoraStep[] = []
  steps = addBase(steps, 'a', 0.8)
  steps = addGroup(steps, [{ name: 'b', share: 0.5 }, { name: 'c', share: 0.5 }], 0.9, 1)
  assert(loraNames(steps).join(',') === 'b,c,a')
  steps = addBase(steps, 'd', 0.5)
  assert(loraNames(steps).join(',') === 'b,c,a,d')
  let threw = false
  try { addBase(steps, 'a', 1) } catch { threw = true }
  assert(threw, 'a name already in the tree is rejected')
  threw = false
  try { addGroup(steps, [{ name: 'b', share: 1 }], 1) } catch { threw = true }
  assert(threw, 'a group member already in the tree is rejected')
})

test('setStep updates a base step\'s strength, or a group\'s strength and normalized shares', () => {
  let steps: LoraStep[] = addGroup(addBase([], 'a', 0.8), [{ name: 'b', share: 1 }, { name: 'c', share: 1 }], 0.9)
  steps = setStep(steps, 1, { strength: 0.6 })
  assert((steps[0] as { strength: number }).strength === 0.6)
  steps = setStep(steps, 2, { strength: 1, shares: [70, 30] })
  const group = steps[1] as { kind: 'group'; strength: number; members: { name: string; share: number }[] }
  assert(group.strength === 1 && JSON.stringify(group.members.map((m) => m.share)) === JSON.stringify([0.7, 0.3]))
})

test('removeLora drops a base step, and a group member; a group left with one member becomes a base step', () => {
  let steps: LoraStep[] = addGroup(addBase([], 'a', 0.8), [{ name: 'b', share: 0.5 }, { name: 'c', share: 0.5 }], 0.9)
  steps = removeLora(steps, { name: 'b' })
  assert(steps.length === 2 && steps[1]!.kind === 'base' && (steps[1] as { name: string }).name === 'c', 'one member left: the group collapses to a base step')
  steps = removeLora(steps, { position: 1 })
  assert(steps.length === 1 && (steps[0] as { name: string }).name === 'c')
  let threw = false
  try { removeLora(steps, { name: 'nope' }) } catch { threw = true }
  assert(threw)
})

test('stepsFromEntries turns the legacy flat list into one base step per entry, in order', () => {
  const steps = stepsFromEntries([{ name: 'a', strength: 0.8 }, { name: 'b', strength: 0.5 }])
  assert(JSON.stringify(steps) === JSON.stringify([{ kind: 'base', name: 'a', strength: 0.8 }, { kind: 'base', name: 'b', strength: 0.5 }]))
})
