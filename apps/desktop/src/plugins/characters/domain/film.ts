import type { VisionKeypoint, VisionPerson, VisionResult } from '~/lib/vision/types'

/**
 * The body points read in the film MiniMax H3 made (the `video-model` source), which `grow_motion` fits the carried motion to
 * (anatomy/grow/film.py): per sampled frame, the one person's 17 body points, her wrists and hands and her feet, in the film's own pixels, each with
 * vision's confidence. Nothing here decides: it is what vision saw, in the shape the op reads.
 */
export const FILM_SCHEMA = 'aistudio.motion.film/1'
/**
 * Every 6th frame of the film is read: at H3's 24 frames a second that is four readings a second, capturing fast hand waves
 * cleanly without aliasing while keeping total CPU vision cost modest.
 */
export const FILM_EVERY = 6
/** At least this share of the sampled frames must have a person for the film's points to be used. */
export const FILM_MIN_SHARE = 0.8

export type FilmPoint = [x: number, y: number, score: number]
export type FilmFrame = { frame: number; time: number; points: Record<string, FilmPoint> }
export type FilmDoc = { schema: typeof FILM_SCHEMA; width: number; height: number; fps: number; every: number; frames: FilmFrame[]; missing: number[] }

/** A sampled frame as the track gives it: its number in the film, its time and vision's reading. */
export type FilmReading = { frame: number; at: number; result: VisionResult | null }

/** The hand's wrist and the tips of its fingers (the 21 hand points are the wrist, then four a finger; the fourth is the tip). */
const handPoint = (name: string) => /_hand_wrist$/.test(name) || /_hand_(thumb|index|middle|ring|pinky)_4$/.test(name)

/** The one person of a reading: the largest box of those vision found (the film is of one person). */
export function subjectOf(result: VisionResult): VisionPerson | null {
  return result.people.reduce<VisionPerson | null>((best, person) => !best || person.box.width * person.box.height > best.box.width * best.box.height ? person : best, null)
}

/**
 * The film's points per sampled frame, scaled from the picture vision read to the film's pixels (the track cuts frames to fit a box; the points
 * are put back on the film's grid). A frame with no person is listed in `missing` and has no points.
 */
export function filmPoints(readings: readonly FilmReading[], film: { width: number; height: number; fps: number }): FilmDoc {
  const frames: FilmFrame[] = []
  const missing: number[] = []
  for (const reading of readings) {
    const person = reading.result ? subjectOf(reading.result) : null
    if (!reading.result || !person) { missing.push(reading.frame); continue }
    const scale = [film.width / reading.result.image.width, film.height / reading.result.image.height] as const
    const points: Record<string, FilmPoint> = {}
    const take = (point: VisionKeypoint) => { points[point.name] = [round(point.x * scale[0]), round(point.y * scale[1]), round(point.score, 3)] }
    for (const point of person.body) take(point)
    for (const point of person.feet) take(point)
    for (const hand of person.hands) for (const point of hand.points) if (handPoint(point.name)) take(point)
    frames.push({ frame: reading.frame, time: Math.round(reading.at * 1000) / 1000, points })
  }
  return { schema: FILM_SCHEMA, width: film.width, height: film.height, fps: film.fps, every: FILM_EVERY, frames, missing }
}

const round = (value: number, places = 1) => Math.round(value * 10 ** places) / 10 ** places

/** Whether enough of the film was read to fit the motion to it, and a sentence saying how much. */
export function filmRead(doc: FilmDoc): { ok: boolean; share: number; sentence: string } {
  const total = doc.frames.length + doc.missing.length
  const share = total ? doc.frames.length / total : 0
  return {
    ok: share >= FILM_MIN_SHARE,
    share,
    sentence: `${doc.frames.length} of ${total} frames (every ${FILM_EVERY}th) have her body points${doc.missing.length ? `; no person found at frame ${doc.missing.join(', ')}` : ''}.`,
  }
}
