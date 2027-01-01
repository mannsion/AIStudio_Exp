import type { VisionPerson, VisionResult } from '~/lib/vision/types'

/**
 * `keypoints.json` for `grow_skeleton`: `{ views: [{ camera, image, person }] }`, one entry per view in which the vision service
 * found a person: the view's row of the views run's `cameras.json` as it is, the size of the picture it read, and its largest
 * person as the service gave it (box, body, face, hands, feet). Pure.
 */

export type KeypointsView = { camera: unknown; image: { width: number; height: number }; person: VisionPerson }

/** The person whose box is largest, or null when there is none. */
export function largestPerson(people: readonly VisionPerson[]): VisionPerson | null {
  let best: VisionPerson | null = null
  for (const person of people) if (!best || person.box.width * person.box.height > best.box.width * best.box.height) best = person
  return best
}

export type KeypointsPicture = { image: { width: number; height: number }; person: VisionPerson }

/** A picture's entry (the design, the portrait): its size and its largest person, or null when it has none. */
export function pictureEntry(result: Pick<VisionResult, 'image' | 'people'> | null): KeypointsPicture | null {
  const person = result && Array.isArray(result.people) ? largestPerson(result.people) : null
  return person && result ? { image: { width: result.image.width, height: result.image.height }, person } : null
}

/** One view's entry, or null when no person was found in it. */
export function keypointsOf(camera: unknown, result: Pick<VisionResult, 'image' | 'people'>): KeypointsView | null {
  const person = largestPerson(result.people ?? [])
  return person ? { camera, image: { width: result.image.width, height: result.image.height }, person } : null
}
