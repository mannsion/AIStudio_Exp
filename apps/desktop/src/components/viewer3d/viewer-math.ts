/**
 * The viewer's deterministic parts, free of three.js and the page: where a layer's mesh comes from (`#node=`), the grow schedule
 * (which layers are in view and how far each has risen for a given `t`), the camera distance that frames a box, the preset
 * directions, the compare split from a pointer and in pixels, and the light's measures: the rig's turn with the camera, the
 * lights' directions, the shadow's reach and the occlusion buffer's size, a walk in place's ground under the feet, and how tightly
 * skin curves (where light scatters through it).
 */

import type { ViewerPreset } from './types'

export type Vec3 = [number, number, number]

/** A layer URL split into the file it loads and the node it shows (`file.glb#node=skin`); null shows the whole file. */
export function layerSource(url: string): { file: string; node: string | null } {
  const hash = url.indexOf('#')
  if (hash < 0) return { file: url, node: null }
  const file = url.slice(0, hash)
  const node = new URLSearchParams(url.slice(hash + 1)).get('node')
  return { file, node: node ? node : null }
}

export type GrowStep = { id: string; state: 'hidden' | 'growing' | 'shown'; fraction: number }

/**
 * Each ordered layer owns an equal share of t: before its share it is hidden, during it it rises (fraction 0..1), after it it stays.
 * t outside 0..1 is clamped; t = 1 shows every layer whole, t = 0 none.
 */
export function growSchedule(order: readonly string[], t: number): GrowStep[] {
  const n = order.length
  const at = clamp01(t) * n
  return order.map((id, index) => {
    const fraction = clamp01(at - index)
    return { id, fraction, state: fraction <= 0 ? 'hidden' : fraction >= 1 ? 'shown' : 'growing' }
  })
}

/** The cut's height for a layer that has risen `fraction` of the way from its floor to its top. */
export function growHeight(fraction: number, minY: number, maxY: number): number {
  return minY + clamp01(fraction) * (maxY - minY)
}

/**
 * How far from a box's centre a camera of vertical field of view `fovDeg` and `aspect` must stand to see the whole box from any side
 * of the turn: the box's half height against the vertical field, its widest horizontal extent against the horizontal one, plus
 * that extent again for the near face, times `margin`.
 */
export function fitDistance(size: Vec3, fovDeg: number, aspect: number, margin = 1.1): number {
  const vertical = Math.max(1e-3, fovDeg) * Math.PI / 360
  const horizontal = Math.atan(Math.tan(vertical) * Math.max(aspect, 0.05))
  const wide = Math.max(size[0], size[2]) / 2
  const tall = size[1] / 2
  const distance = Math.max(tall / Math.tan(vertical), wide / Math.tan(horizontal)) + wide
  return Math.max(distance, 1e-3) * margin
}

/** Where the camera sits from the target for each preset, a unit vector (+Y up, the front on +Z). */
export function presetDirection(preset: ViewerPreset): Vec3 {
  switch (preset) {
    case 'front': return [0, 0, 1]
    case 'back': return [0, 0, -1]
    case 'side': return [1, 0, 0]
    case 'threeQuarter': return normalize([1, 0.35, 1.2])
  }
}

/** The compare split (0..1 across the view) for a pointer at `clientX` over a box starting at `left` of `width` pixels. */
export function splitAt(clientX: number, left: number, width: number): number {
  return width > 0 ? clamp01((clientX - left) / width) : 0.5
}

/** The compare sides in pixels across `width` for a split at `split` (0..1): `[start, width]` of the left, then of the right. */
export function splitSpans(split: number, width: number): [[number, number], [number, number]] {
  const at = Math.round(width * clamp01(split))
  return [[0, at], [at, width - at]]
}

/** The light rig's turn about +Y: the camera's azimuth around what it looks at, so the lights keep their place in the view. */
export function rigTurn(camera: Vec3, target: Vec3): number {
  const x = camera[0] - target[0], z = camera[2] - target[2]
  return Math.hypot(x, z) < 1e-9 ? 0 : Math.atan2(x, z)
}

/** A direction given in the camera's frame (+Z towards the camera at turn 0) turned by `turn` about +Y, as a unit vector. */
export function turnedDirection(direction: Vec3, turn: number): Vec3 {
  const [x, y, z] = normalize(direction)
  const cos = Math.cos(turn), sin = Math.sin(turn)
  return [x * cos + z * sin, y, -x * sin + z * cos]
}

/** How far the key's shadow box reaches around a box's centre: half its diagonal with a margin for the shadow on the floor. */
export function shadowReach(size: Vec3, margin = 1.15): number {
  return Math.max(Math.hypot(size[0], size[1], size[2]) / 2 * margin, 1e-3)
}

/**
 * The occlusion buffer for a drawing buffer of `width` × `height` at `pixelRatio`: the view in CSS pixels (a 2x screen's buffer
 * halved, never more than the buffer) times `scale`, at least one pixel each way.
 */
export function occlusionSize(width: number, height: number, pixelRatio: number, scale = 1): [number, number] {
  const at = Math.min(1, Math.max(0, scale) / Math.max(pixelRatio, 1))
  return [Math.max(1, Math.round(width * at)), Math.max(1, Math.round(height * at))]
}

/**
 * The key under which a walk-in-place clip's glTF `extras` (three.js: the clip's `userData`) carries its ground speed: metres a
 * second along the character's forward axis (+Z).
 */
export const GROUND_SPEED = 'groundSpeed'

/** A clip's ground speed from its extras: a finite number under `GROUND_SPEED`, else 0 (a clip that does not walk in place). */
export function groundSpeedOf(extras: unknown): number {
  const value = extras && typeof extras === 'object' ? (extras as Record<string, unknown>)[GROUND_SPEED] : undefined
  return typeof value === 'number' && Number.isFinite(value) ? value : 0
}

/** Where a grid of `cell` sized squares sits after the ground has passed `distance` under the feet: 0..cell, repeating. */
export function groundShift(distance: number, cell: number): number {
  if (!(cell > 0) || !Number.isFinite(distance)) return 0
  const shift = distance % cell
  return shift < 0 ? shift + cell : shift
}

/** A clip whose root travels farther than this over the floor is followed by the camera; an in-place one is not. */
export const FOLLOW_TRAVEL_M = 0.25
/** How quickly the camera catches up with the root (seconds), and the jump of the root in one frame that means the clip looped or was sought. */
export const FOLLOW_TAU_S = 0.25
export const FOLLOW_JUMP_M = 0.35

/** How far a root's position track (flat x, y, z) travels over the floor plane: the diagonal of its x and z extent. */
export function floorTravel(values: ArrayLike<number>): number {
  let lowX = Infinity, highX = -Infinity, lowZ = Infinity, highZ = -Infinity
  for (let i = 0; i + 2 < values.length; i += 3) {
    lowX = Math.min(lowX, values[i]!)
    highX = Math.max(highX, values[i]!)
    lowZ = Math.min(lowZ, values[i + 2]!)
    highZ = Math.max(highZ, values[i + 2]!)
  }
  return Number.isFinite(lowX) ? Math.hypot(highX - lowX, highZ - lowZ) : 0
}

/**
 * One step of the camera following a travelling root, on the floor plane. `state` is where the camera has got to and where the root
 * was last frame (null at the start or after a seek: it only takes them); `root` is where the root is now. The camera closes on the
 * root exponentially (time constant FOLLOW_TAU_S), so the hips' sway does not shake the view; a root that jumps more than FOLLOW_JUMP_M
 * in a frame (the clip came round again, or it was sought) is followed at once. Returns the step to add to the camera and its target.
 */
export function followStep(state: { at: [number, number]; raw: [number, number] } | null, root: [number, number], dt: number): { state: { at: [number, number]; raw: [number, number] }; step: [number, number] } {
  if (!state) return { state: { at: [...root], raw: [...root] }, step: [0, 0] }
  const jumped = Math.hypot(root[0] - state.raw[0], root[1] - state.raw[1]) > FOLLOW_JUMP_M
  const k = jumped ? 1 : 1 - Math.exp(-Math.max(0, dt) / FOLLOW_TAU_S)
  const step: [number, number] = [(root[0] - state.at[0]) * k, (root[1] - state.at[1]) * k]
  return { state: { at: [state.at[0] + step[0], state.at[1] + step[1]], raw: [...root] }, step }
}

/**
 * How tightly a surface curves at each vertex (1/m): the mean over the vertex's edges of how much the normals turn along the edge
 * per unit length, |(n_a - n_b) · (p_a - p_b)| / |p_a - p_b|², so a sphere of radius r gives 1/r and a plane 0. `positions` and
 * `normals` hold xyz per vertex; `index` three vertices per triangle (null: the vertices in threes). A vertex on no edge gets 0.
 */
export function surfaceCurvature(positions: ArrayLike<number>, normals: ArrayLike<number>, index: ArrayLike<number> | null): Float32Array {
  const count = Math.floor(positions.length / 3)
  const sum = new Float64Array(count), edges = new Uint32Array(count)
  const corners = index ? index.length : count
  const at = (k: number) => index ? index[k]! : k
  const edge = (a: number, b: number) => {
    const dx = positions[3 * a]! - positions[3 * b]!, dy = positions[3 * a + 1]! - positions[3 * b + 1]!, dz = positions[3 * a + 2]! - positions[3 * b + 2]!
    const length = dx * dx + dy * dy + dz * dz
    if (!(length > 0)) return
    const turn = Math.abs((normals[3 * a]! - normals[3 * b]!) * dx + (normals[3 * a + 1]! - normals[3 * b + 1]!) * dy + (normals[3 * a + 2]! - normals[3 * b + 2]!) * dz) / length
    sum[a] += turn; sum[b] += turn
    edges[a]++; edges[b]++
  }
  for (let k = 0; k + 2 < corners; k += 3) {
    const a = at(k), b = at(k + 1), c = at(k + 2)
    edge(a, b); edge(b, c); edge(c, a)
  }
  const out = new Float32Array(count)
  for (let v = 0; v < count; v++) out[v] = edges[v] ? sum[v]! / edges[v]! : 0
  return out
}

/** A download's share done, or null when the size is not known; never above `ceiling` (the rest is preparing the mesh). */
export function downloadFraction(loaded: number, total: number, ceiling = 0.9): number | null {
  if (!(total > 0)) return null
  return Math.min(ceiling, Math.max(0, loaded / total) * ceiling)
}

export function clamp01(value: number): number {
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0
}

function normalize(v: Vec3): Vec3 {
  const length = Math.hypot(v[0], v[1], v[2]) || 1
  return [v[0] / length, v[1] / length, v[2] / length]
}
