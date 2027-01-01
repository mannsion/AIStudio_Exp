import { test } from 'bun:test'
import {
  clampGeometry,
  placeFloatingWindow,
  reclampFloatingWindows,
  type FloatingWindow,
} from '../../src/components/floating/floating-store.ts'
import { TEST_POLICIES } from '../support/settings.ts'

const policy = TEST_POLICIES.ui.floating
const DEFAULT_MIN_SIZE = { width: policy.minWidth, height: policy.minHeight }
const HEADER_HEIGHT = policy.headerHeight

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** A minimal FloatingWindow fixture; only the geometry fields matter to these pure functions. */
function windowFixture(geometry: { x: number; y: number; width: number; height: number }, extra: Partial<FloatingWindow> = {}): FloatingWindow {
  return { id: 'fixture', title: 'Fixture', content: null, z: 1, maximized: false, ...geometry, ...extra }
}

test('first placement is centered and clamped to a small viewport', () => {
  // No group memory and a viewport smaller than both the default size and the min size: the
  // window is pinned to min size, centering goes negative, and the clamp pulls the header back
  // onto screen without forcing the window fully on-screen (it is still bigger than the viewport).
  const geometry = placeFloatingWindow({}, {}, [], { width: 250, height: 180 }, policy)
  assert(geometry.width === DEFAULT_MIN_SIZE.width && geometry.height === DEFAULT_MIN_SIZE.height, `expected min size, got ${JSON.stringify(geometry)}`)
  assert(geometry.x === -15, `expected centered x of -15, got ${geometry.x}`)
  assert(geometry.y === 0, `expected y clamped up to 0, got ${geometry.y}`)
})

test('a second window of the same group cascades 24px off the first', () => {
  const viewport = { width: 1280, height: 800 }
  const remembered = { x: 100, y: 80, width: 400, height: 300 }
  const groups = { viewer: remembered }
  const openWindows = [windowFixture(remembered, { id: 'a', group: 'viewer' })]
  const geometry = placeFloatingWindow({ group: 'viewer' }, groups, openWindows, viewport, policy)
  assert(geometry.x === remembered.x + 24 && geometry.y === remembered.y + 24, `expected a 24px cascade, got ${JSON.stringify(geometry)}`)
  assert(geometry.width === remembered.width && geometry.height === remembered.height, 'cascade must keep the group size')
})

test('a group remembers where its last window was, after it closes', () => {
  const viewport = { width: 1280, height: 800 }
  // The first window of the group opens at its requested size, centered (no memory yet).
  const first = placeFloatingWindow({ group: 'inspector', size: { width: 360, height: 240 } }, {}, [], viewport, policy)
  // It closes: the store would save `first` as the group's geometry. No window of the group is open now.
  const groups = { inspector: first }
  // A later window of the same group reopens at that remembered spot and size, ignoring any default.
  const second = placeFloatingWindow({ group: 'inspector' }, groups, [], viewport, policy)
  assert(second.x === first.x && second.y === first.y && second.width === first.width && second.height === first.height,
    `expected the remembered geometry, got ${JSON.stringify(second)} vs ${JSON.stringify(first)}`)
})

test('clamping keeps the header reachable after a viewport shrink', () => {
  const offscreen = windowFixture({ x: 1300, y: 900, width: 400, height: 300 })
  const [reclamped] = reclampFloatingWindows([offscreen], { width: 800, height: 600 }, policy)
  assert(reclamped, 'expected a reclamped window')
  // At least 48px of the header must stay horizontally on screen, and it must sit above the new bottom edge.
  assert(reclamped.x <= 800 - 48, `expected x pulled left of ${800 - 48}, got ${reclamped.x}`)
  assert(reclamped.y <= 600 - HEADER_HEIGHT, `expected y pulled above ${600 - HEADER_HEIGHT}, got ${reclamped.y}`)
  assert(reclamped.y >= 0, 'the header must not be pushed above the viewport top')
})

test('minSize is enforced when a resize would shrink the window below it', () => {
  const shrunk = clampGeometry({ x: 100, y: 100, width: 50, height: 40 }, { width: 1280, height: 800 }, policy, DEFAULT_MIN_SIZE)
  assert(shrunk.width === DEFAULT_MIN_SIZE.width, `expected width clamped to ${DEFAULT_MIN_SIZE.width}, got ${shrunk.width}`)
  assert(shrunk.height === DEFAULT_MIN_SIZE.height, `expected height clamped to ${DEFAULT_MIN_SIZE.height}, got ${shrunk.height}`)
})
