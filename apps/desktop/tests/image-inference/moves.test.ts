import { test } from 'bun:test'
import { CAMERA_ELEVATIONS, CAMERA_VIEWS, planMove } from '../../src/lib/image-inference/moves.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function fails(run: () => unknown, part: string) {
  try { run() } catch (error) {
    assert(error instanceof Error && error.message.includes(part), `Expected an error with "${part}", got ${error instanceof Error ? error.message : error}`)
    return
  }
  throw new Error(`Expected an error with "${part}"`)
}

test('camera: names, partial names and degrees pick the view', () => {
  assert(CAMERA_VIEWS.length === 12 && CAMERA_ELEVATIONS.length === 4)
  assert(planMove({ move: 'camera', view: 'back view' }).instruction === '<mva> back view, eye-level shot')
  assert(planMove({ move: 'camera', view: 'Back-Left' }).instruction.includes('back-left view,'))
  assert(planMove({ move: 'camera', view: 'right side' }).instruction.includes('right side view,'))
  assert(planMove({ move: 'camera', view: 'front-right quarter' }).instruction.includes('front-right quarter view,'))
  assert(planMove({ move: 'camera', view: 90 }).instruction.includes('right side view'))
  assert(planMove({ move: 'camera', view: 100 }).instruction.includes('right side view'))
  assert(planMove({ move: 'camera', view: -90 }).instruction.includes('left side view'))
  assert(planMove({ move: 'camera', view: 359 }).instruction.includes('front view'))
  assert(planMove({ move: 'camera', view: '180' }).instruction.includes('back view'))
})

test('camera: elevation, close-up, strength, LoRA, stage and label', () => {
  const plan = planMove({ move: 'camera', view: 'back-left view', elevation: 'High Angle', closeUp: true, strength: 0.8 })
  assert(plan.instruction === '<mva> back-left view, high-angle shot close-up')
  assert(plan.loras.length === 1 && plan.loras[0].strength === 0.8 && plan.loras[0].name.includes('multiple_angles'))
  assert(plan.stages.join() === 'qwen-image-angles')
  assert(plan.label === 'Camera: back-left view, high-angle')
  assert(planMove({ move: 'camera', view: 'front view' }).loras[0].strength === 0.8, 'the camera turns at 0.8 by default (1.0 copies the picture with some seeds)')
  assert(plan.references.length === 0 && plan.control === null && plan.size === null)
})

test('camera: errors are plain sentences', () => {
  fails(() => planMove({ move: 'camera', view: 'sideways' }), '"sideways" is not a view. The views are: front view')
  fails(() => planMove({ move: 'camera', view: 'back', elevation: 'low' }), '"low" is not an elevation')
  fails(() => planMove({ move: 'camera', view: 'back', strength: 2 }), 'between 0 and 1.5')
})

test('pose and restage: a control guide, no references', () => {
  const pose = planMove({ move: 'pose', from: 'Dancer' })
  assert(pose.control?.type === 'pose' && pose.control.from === 'Dancer' && pose.control.strength === 1)
  assert(pose.references.length === 0 && pose.instruction.startsWith('Redraw this picture'))
  assert(planMove({ move: 'pose', from: 'x', strength: 1.5 }).control?.strength === 1.5)
  fails(() => planMove({ move: 'pose', from: 'x', strength: 3 }), 'between 0 and 2')
  const restage = planMove({ move: 'restage', from: 'Room', guide: 'depth', prompt: ' A cave. ' })
  assert(restage.control?.type === 'depth' && restage.control.from === 'Room')
  assert(restage.instruction === 'A cave. Use <image1> only as the layout guide: draw a new picture of what these words say, not a copy of <image1>.')
})

test('outfit: image 2 and the outfit-swap LoRA', () => {
  const plan = planMove({ move: 'outfit', from: 'Red coat', what: 'the red coat' })
  assert(plan.references.join() === 'Red coat')
  assert(plan.instruction.startsWith('Dress the person in <image1> in the red coat shown in <image2>.'))
  assert(plan.loras[0].name.includes('outfit-swap') && plan.loras[0].strength === 1 && plan.stages.length === 0)
  fails(() => planMove({ move: 'outfit', from: 'x', what: '  ' }), 'Say what they wear')
})

test('relight: trailing punctuation goes', () => {
  const plan = planMove({ move: 'relight', light: 'warm evening sun. ' })
  assert(plan.instruction.startsWith('Relight the scene: warm evening sun. Keep every person'))
  assert(plan.loras.length === 0)
})

test('extend: aspect or size, default fill words', () => {
  const aspect = planMove({ move: 'extend', aspect: '21:9' })
  assert(aspect.size?.value === '21:9' && aspect.size.fit === 'extend')
  assert(aspect.instruction.startsWith('Continue the scene naturally'))
  const size = planMove({ move: 'extend', size: '2048x864', fill: ' more quay ' })
  assert(size.size?.value === '2048x864' && size.instruction === 'more quay')
  fails(() => planMove({ move: 'extend' }), 'Say the new shape')
  fails(() => planMove({ move: 'extend', size: '2048' }), 'is not WIDTHxHEIGHT')
  fails(() => planMove({ move: 'extend', aspect: '10:1' }), 'too narrow')
})

test('next-scene: prefix once, LoRA at 0.7', () => {
  const plan = planMove({ move: 'next-scene', words: 'Camera pulls back to the street' })
  assert(plan.instruction === 'Next Scene: Camera pulls back to the street')
  assert(planMove({ move: 'next-scene', words: 'next scene: a door' }).instruction === 'next scene: a door')
  assert(plan.loras[0].strength === 0.7 && plan.stages.join() === 'qwen-image-next-scene')
  fails(() => planMove({ move: 'next-scene', words: ' ' }), 'Say what the next scene shows')
})
