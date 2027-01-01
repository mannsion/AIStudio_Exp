import type { VisionResult } from '../../../../../infrastructure/vision/contracts/api'

/**
 * Vision: where things are in every picture the app makes or takes in (the vision service, infrastructure/vision). The
 * service's own types are its contract (infrastructure/vision/contracts/api.ts); this file is what the app keeps.
 */
export type {
  VisionAnalyzer, VisionBox, VisionCpu, VisionFace, VisionHand, VisionKeypoint, VisionObject, VisionPerson, VisionPipeline, VisionPoint,
  VisionResult, VisionStatus,
} from '../../../../../infrastructure/vision/contracts/api'

/**
 * What is kept in a picture's metadata (`vision`, src/lib/pictures/types.ts; before pictures carried metadata, beside it as `<picture path>.vision.json`):
 * - `pending`: analysis started at `at` (a pending record much older than the service's timeout is stale: read as failed);
 * - `ready`: the result, made by `engine` (the vision engine's id) from the picture as it was then;
 * - `failed`: the service answered with an error;
 * - `unavailable`: vision is off on this machine, or the service was not ready in time (`reason` says which).
 */
export type VisionRecord =
  | { version: 1; state: 'pending'; at: number; engine: string }
  | { version: 1; state: 'ready'; at: number; engine: string; result: VisionResult }
  | { version: 1; state: 'failed'; at: number; engine: string; error: string }
  | { version: 1; state: 'unavailable'; at: number; reason: string }

export type VisionState = VisionRecord['state']

/** The old sidecar of a picture (folded into its metadata when read): `images/abc/image.png` → `images/abc/image.png.vision.json`. */
export const visionPathOf = (picturePath: string) => `${picturePath}.vision.json`

/** The pictures the vision step reads: what the service decodes. */
export const VISION_PICTURE = /\.(png|jpe?g|webp)$/i

/** A result in a line, for summaries and agents: "2 people · cup, chair, 3 bottles" (empty picture: "nothing found"). */
export function visionSummaryText(result: Pick<VisionResult, 'summary'>): string {
  const people = result.summary.people
  const objects = Object.entries(result.summary.objects).filter(([label]) => label !== 'person').sort((a, b) => b[1] - a[1])
  const parts = [
    people ? `${people} ${people === 1 ? 'person' : 'people'}` : '',
    objects.map(([label, count]) => count > 1 ? `${count} ${label}${label.endsWith('s') ? '' : 's'}` : label).join(', '),
  ].filter(Boolean)
  return parts.length ? parts.join(' · ') : 'nothing found'
}

/**
 * What the app's vision boot gate reports while it gets the vision service ready (after runtime setup, before the
 * plugins): off (the service is disabled on this machine), fetching the models through Weightroom, the service preparing
 * them, ready, or failed with a sentence to show and a retry.
 */
export type VisionBoot =
  | { state: 'off'; reason: string }
  | { state: 'downloading'; detail: string; progress: { bytesDone: number; bytesTotal: number | null } | null }
  | { state: 'preparing'; detail: string; progress: { done: number; total: number } | null }
  | { state: 'ready'; engine: string; device: string }
  | { state: 'failed'; error: string }
