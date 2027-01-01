/**
 * The ten known cameras the views are drawn from and the sculpt is built through: Pixal3D's full-body rig as the engines have it
 * (infrastructure/engines/common/view_cameras.py). A 20° field of view at 3.1192 units from the middle of the figure, so the frame is
 * 1.1 units tall and the figure's longest side (about 1 unit) fills 1/1.1 of it: its height, or the arm span of a T pose wider than it
 * is tall (the design is square and `comfy hero-frame` frames its cut-out by its longest side). Eight cameras round the figure at eye level, the two
 * front diagonals again from 20° above, and the two profile cameras raised by 20° (`SIDE_ELEVATION`), so the near hand of a T pose
 * lands below the shoulder and not on the jaw.
 *
 * The generator's frame (the sculpt as Pixal3D's engine writes it): +Y up, the front toward +Z, the subject's left toward +X, model
 * units (the figure's longest side about 1 unit). Azimuth turns from the front toward the subject's left (90 is the left profile), elevation
 * lifts the camera above the middle of the figure. Every camera looks at the origin with its up toward +Y. Pure.
 */

export const FOV_DEG = 20
export const DISTANCE = 3.1192049980163574
/** How much bigger the frame is than the figure's longest side. */
export const FRAME_PAD = 1.1
/** How far above eye level the two profile cameras stand (the views flow's `sideElevation`). */
export const SIDE_ELEVATION = 20
/** The size the views are cut to (the engine's `view-matte` size, what Pixal3D reads). */
export const VIEW_SIZE = 1024

export const CAMERA_IDS = ['front', 'left', 'back', 'right', 'frontLeft', 'backLeft', 'backRight', 'frontRight', 'frontLeftHigh', 'frontRightHigh'] as const
export type CameraId = (typeof CAMERA_IDS)[number]

export interface Camera {
  id: CameraId
  /** What the studio calls it. */
  label: string
  /** The file name the engines give its view (inside `views/`). */
  file: string
  azimuthDeg: number
  elevationDeg: number
}

/** The engines' own names; the profile files keep their eye-level name when the camera is raised, as the engines do. */
const RIG: readonly [CameraId, string, string, number, number][] = [
  ['front', 'Front', 'view00_azim000.png', 0, 0],
  ['left', 'Left side', 'view01_azim090.png', 90, 0],
  ['back', 'Back', 'view02_azim180.png', 180, 0],
  ['right', 'Right side', 'view03_azim270.png', 270, 0],
  ['frontLeft', 'Front left', 'view04_azim045.png', 45, 0],
  ['backLeft', 'Back left', 'view05_azim135.png', 135, 0],
  ['backRight', 'Back right', 'view06_azim225.png', 225, 0],
  ['frontRight', 'Front right', 'view07_azim315.png', 315, 0],
  ['frontLeftHigh', 'High front left', 'view08_azim045_elev020.png', 45, 20],
  ['frontRightHigh', 'High front right', 'view09_azim315_elev020.png', 315, 20],
]

/** The ten cameras in the rig's order, the profile cameras raised by `sideElevation`. */
export function cameras(sideElevation = SIDE_ELEVATION): Camera[] {
  const raised = Math.round(sideElevation)
  return RIG.map(([id, label, file, azimuthDeg, elevation]) => ({ id, label, file, azimuthDeg, elevationDeg: id === 'left' || id === 'right' ? raised : elevation }))
}

export const CAMERAS: readonly Camera[] = cameras()

export function cameraOf(id: string): Camera | null {
  return CAMERAS.find((camera) => camera.id === id) ?? null
}

/** The path of a camera's view inside a views run (`views/view00_azim000.png`): the engines read them under these names. */
export const viewPath = (camera: Pick<Camera, 'file'>) => `views/${camera.file}`

type Vec3 = [number, number, number]

/** Rounded as the engines round their sines, so 90° gives an exact 0 and 1. */
const trig = (degrees: number) => {
  const radians = (degrees * Math.PI) / 180
  return { sin: Math.round(Math.sin(radians) * 1e10) / 1e10, cos: Math.round(Math.cos(radians) * 1e10) / 1e10 }
}

/** Where the camera stands in the generator's frame. */
export function cameraPosition(camera: Pick<Camera, 'azimuthDeg' | 'elevationDeg'>, distance = DISTANCE): Vec3 {
  const a = trig(camera.azimuthDeg)
  const e = trig(camera.elevationDeg)
  return [distance * a.sin * e.cos, distance * e.sin, distance * a.cos * e.cos]
}

/**
 * The camera-to-world matrix in the generator's frame, rows of a 4×4 (OpenGL convention: the columns are the camera's right, up and
 * back, then its position; it looks down its own −Z). It is the engines' `camera_transform` with Pixal3D's Z-up world turned to
 * Y-up (x, y, z) → (x, z, −y).
 */
export function cameraToWorld(camera: Pick<Camera, 'azimuthDeg' | 'elevationDeg'>, distance = DISTANCE): number[][] {
  const a = trig(camera.azimuthDeg)
  const e = trig(camera.elevationDeg)
  const right: Vec3 = [a.cos, 0, -a.sin]
  const up: Vec3 = [-a.sin * e.sin, e.cos, -a.cos * e.sin]
  const back: Vec3 = [a.sin * e.cos, e.sin, a.cos * e.cos]
  const position = cameraPosition(camera, distance)
  return [0, 1, 2].map((row) => [right[row]!, up[row]!, back[row]!, position[row]!]).concat([[0, 0, 0, 1]])
}

/** The focal length in pixels of a view `width` wide (2903.7 at 1024). */
export const focalPixels = (width: number) => width / 2 / Math.tan(((FOV_DEG / 2) * Math.PI) / 180)

/** One row of `cameras.json`, what the paint op reads beside the views (infrastructure/anatomy/anatomy/grow/paint_views.py). */
export interface CameraRecord {
  id: CameraId
  /** The view's flat file name, as the paint op reads it (`view00_azim000.png`); inside the views run it is at `views/<file>`. */
  file: string
  azimuthDeg: number
  elevationDeg: number
  fovDeg: number
  distance: number
  width: number
  height: number
}

/** `cameras.json` for the views that were made, in the rig's order. */
export function cameraRecords(made: readonly CameraId[], size = VIEW_SIZE, rig: readonly Camera[] = CAMERAS): CameraRecord[] {
  return rig.filter((camera) => made.includes(camera.id)).map((camera) => ({
    id: camera.id, file: camera.file, azimuthDeg: camera.azimuthDeg, elevationDeg: camera.elevationDeg,
    fovDeg: FOV_DEG, distance: DISTANCE, width: size, height: size,
  }))
}

/**
 * Where a point lands in a square view `size` pixels wide: (column, row), rows from the top. The point is in the frame the views are
 * rendered in (the generator's frame times the guide renderer's scale: +Y up, front +Z).
 */
export function projectPoint(point: Vec3, camera: Pick<Camera, 'azimuthDeg' | 'elevationDeg'>, size: number): [number, number] {
  const matrix = cameraToWorld(camera)
  const offset = [0, 1, 2].map((row) => point[row]! - matrix[row]![3]!)
  const along = (column: number) => offset.reduce((sum, value, row) => sum + value * matrix[row]![column]!, 0)
  const half = Math.tan(((FOV_DEG / 2) * Math.PI) / 180)
  const away = -along(2)
  return [(along(0) / away / half * 0.5 + 0.5) * size, (0.5 - along(1) / away / half * 0.5) * size]
}

/** What the head ring reads of `bust.json` (infrastructure/anatomy `grow_bust`): the similarity from its unit frame to the guess's, the renderer's scale and the head. */
export type BustFrame = {
  frame: { alignedScale: number }
  similarity: { scale: number; translation: Vec3 }
  measured: { neck: { x: number; y: number; z: number }; head: { reach: number } }
}

/** A point of the guess's frame in the bust's views (its unit frame times the renderer's scale). */
export const bustPoint = (bust: BustFrame, point: Vec3): Vec3 =>
  [0, 1, 2].map((axis) => (point[axis]! - bust.similarity.translation[axis]!) / bust.similarity.scale * bust.frame.alignedScale) as Vec3

/**
 * A pixel of the body's front view (`size` square) in the bust's front view: the body's view sees the guess times the renderer's
 * scale; the pixel's ray is met at `depth` (the guess's frame: how far forward the point stands) and that point is seen by the bust's
 * front camera. For a point on the face, the depth of the face's front (the neck's middle and the head's reach forward of it).
 */
export function bodyToBustPixel(pixel: readonly [number, number], bust: BustFrame, depth: number, size: number): [number, number] {
  const half = Math.tan(((FOV_DEG / 2) * Math.PI) / 180)
  const scale = bust.frame.alignedScale
  const x = ((pixel[0] + 0.5) / size) * 2 - 1, y = 1 - ((pixel[1] + 0.5) / size) * 2
  const reach = DISTANCE - depth * scale
  const guess: Vec3 = [(x * half * reach) / scale, (y * half * reach) / scale, depth]
  return projectPoint(bustPoint(bust, guess), { azimuthDeg: 0, elevationDeg: 0 }, size)
}

/** The depth of the face's front in the guess's frame, as `bodyToBustPixel` meets the eyes: the neck's middle and the head's reach forward of it. */
export const faceDepth = (bust: BustFrame) => bust.measured.neck.z + bust.measured.head.reach
