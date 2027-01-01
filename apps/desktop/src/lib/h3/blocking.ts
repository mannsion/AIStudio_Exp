import type { H3Blocking, H3BlockingBox, H3BlockingEntity } from '~/lib/video/types'

/**
 * The layout control's track of a blocking (where everyone stands in a shot, as boxes in thousandths of the frame): one coloured
 * entry per drawn entity with its boxes at key frames. Pure: no I/O, no React.
 */

/** One colour per drawn entity of the layout video, in order: saturated and well apart (colour boxes on white). */
export const ENTITY_COLORS: readonly [number, number, number][] = [
  [255, 0, 0], [0, 200, 0], [0, 0, 255], [255, 230, 0], [255, 0, 255], [0, 230, 255], [255, 128, 0], [128, 0, 200],
]

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

/** One entity's keys on the layout video's frames: its box at each key frame, the layout control's `keys`. */
export type LayoutTrack = {
  width: number
  height: number
  frames: number
  entities: { name: string; color: [number, number, number]; keys: { frame: number; box: H3BlockingBox }[] }[]
}

/**
 * The layout control's track for a shot of `frames` frames at `canvas`: one entry per drawn entity (not a set, not worn) in its colour
 * from `ENTITY_COLORS`, with keys at frame 0, at each midpoint (frame = round(at × (frames − 1))) and at the last frame (its end box,
 * or its start when it does not move). A later key on the same frame replaces an earlier one.
 */
export function layoutTrack(blocking: H3Blocking, frames: number, canvas: { width: number; height: number }): LayoutTrack {
  const count = Math.max(1, Math.round(frames))
  const last = count - 1
  const drawn = blocking.entities.filter((entity) => !entity.worn?.trim() && entity.kind !== 'set')
  return {
    width: canvas.width,
    height: canvas.height,
    frames: count,
    entities: drawn.map((entity, index) => ({ name: entity.name, color: ENTITY_COLORS[index % ENTITY_COLORS.length], keys: trackKeys(entity, last) })),
  }
}

function trackKeys(entity: H3BlockingEntity, last: number): { frame: number; box: H3BlockingBox }[] {
  const points = [
    { frame: 0, box: entity.start },
    ...(entity.mid ?? []).map((point) => ({ frame: Math.round(clamp(point.at, 0, 1) * last), box: point.box })),
    { frame: last, box: entity.end ?? entity.start },
  ].sort((a, b) => a.frame - b.frame)
  return points.filter((point, index) => points[index + 1]?.frame !== point.frame)
}
