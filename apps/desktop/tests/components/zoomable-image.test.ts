import { test } from 'bun:test'
import { zoomStop as configuredZoomStop } from '../../src/components/zoomable-image.tsx'
import { TEST_POLICIES } from '../support/settings.ts'

const zoomStop = (scale: number, direction: 1 | -1) => configuredZoomStop(scale, direction, TEST_POLICIES.ui.zoom)

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('zoom steps land on round percentages', () => {
  const pct = (scale: number) => Math.round(scale * 100)
  assert(pct(zoomStop(0.53, 1)) === 60 && pct(zoomStop(0.53, -1)) === 50, '53% → 60% / 50%')
  assert(pct(zoomStop(0.6, 1)) === 70 && pct(zoomStop(0.6, -1)) === 50, 'from a stop to the next one')
  assert(pct(zoomStop(1, 1)) === 110 && pct(zoomStop(1, -1)) === 90)
  assert(pct(zoomStop(2, 1)) === 225 && pct(zoomStop(2, -1)) === 190, '25% steps above 200%')
  assert(pct(zoomStop(4, 1)) === 450 && pct(zoomStop(0.1, -1)) === 10 && pct(zoomStop(8, 1)) === 800, 'bounded to 10%–800%')
})
