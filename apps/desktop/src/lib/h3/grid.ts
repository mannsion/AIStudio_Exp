import { H3_FPS, H3_SECONDS, h3TailFrames } from '~/lib/video/h3'

/**
 * H3's frame grid and the token arithmetic that follows from it, for the capability
 * model (validate, tokens, compile) and the cost estimator. Pure: no state. `src/lib/video/h3.ts` has the same grid for the 4–15 s
 * clips of Scratch, clamped to what they render; here a length is free to go past that (the node takes 5–3600 frames).
 */

/** H3 renders 24 frames a second. */
export { H3_FPS }

/** The audio latent: 40 steps a second, 2 rows each. */
const AUDIO_ROWS_PER_SECOND = 80

/** A frame count snapped up to H3's 17k+5 grid (5, 22, 39 … 107, 124 … 362 …), at least 5. */
export function onGrid(frames: number): number {
  const wanted = Math.max(5, Math.round(Number.isFinite(frames) ? frames : 5))
  return wanted + ((5 - (wanted % 17)) + 17) % 17
}

/** The frames of a length in seconds at 24 fps, on the grid, with no 4–15 s clamp (5 s is 124, 10 s 243, 15 s 362, 20 s 481). */
export function framesForSeconds(seconds: number): number {
  return onGrid(Math.round((Number.isFinite(seconds) ? seconds : H3_SECONDS.default) * H3_FPS))
}

/** The length of a frame count in seconds (124 frames are 5.1667 s). */
export const secondsOfFrames = (frames: number) => frames / H3_FPS

/**
 * The most 17k+5 frames within `frames` (at least 5): how a clip pinned or sent as a reference is cut, since the model keeps a
 * clip's first frames on the grid and drops the rest. The same rule as `h3TailFrames`.
 */
export const tailOnGrid = (frames: number) => h3TailFrames(frames)

/** Latent frames of a clip: the first 5 frames make 2, then every 17 make 5 (124 frames are 37, 362 are 107). */
export function latentFrames(frames: number): number {
  if (!(frames > 5)) return 2
  return Math.floor((frames - 5) / 17) * 5 + 2
}

/** Whole 32-pixel cells across a side (the nearest multiple of 32, at least one). */
const cells = (pixels: number) => Math.max(1, Math.round(pixels / 32))

/** DiT tokens of one latent frame at a size: one per 32×32 pixels (1,008 at 1344×768). Sides that are not multiples of 32 round to the nearest. */
export const tokensPerLatentFrame = (width: number, height: number) => cells(width) * cells(height)

/** The audio rows for `seconds` of sound: 2 rows for each of the 40 steps a second. */
export const audioRowsOfSeconds = (seconds: number) => 2 * Math.round(Math.max(0, seconds) * (AUDIO_ROWS_PER_SECOND / 2))

/** The audio rows of a generation of `frames` frames (124 frames are 414 rows, 362 are 1,206). */
export const audioRows = (frames: number) => audioRowsOfSeconds(secondsOfFrames(frames))

/** The frame a time in seconds lands on in a shot of `frames`: its time at 24 fps, within the shot, the last frame at or past the end. */
export function frameAtSeconds(at: number, frames: number): number {
  const last = Math.max(0, frames - 1)
  if (!Number.isFinite(at) || at <= 0) return 0
  if (at >= secondsOfFrames(frames)) return last
  return Math.min(last, Math.round(at * H3_FPS))
}

/** The frame a pin lands on: -1 is the last frame of the shot (pictures only), any other frame is itself. */
export const pinFrame = (frame: number, frames: number) => (frame === -1 ? Math.max(0, frames - 1) : frame)
