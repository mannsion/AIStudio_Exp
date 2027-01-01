import { defaultStoredPicture, madePicture } from '~/lib/pictures/carry'
import type { PictureLineage, PictureMetadata, StoredPicture } from '~/lib/pictures/types'
import { lorasOfParameters } from '~/lib/image-inference/loras'
import { scratchPictureRef } from '~/plugins/image-edit/make/contracts/picture'
import type { ImageOperation, ScratchImageMetadata } from '~/plugins/image-edit/make/contracts/types'

/**
 * Make images as pictures (src/lib/pictures/types.ts), pure: the stored block a run starts an image with, the block an
 * older record reads as, and everything a picture's metadata derives from the record. Server and tests share it.
 */

/** An image of the session a run read, and what it was to the run. */
export type RunSource = { imageId: string; label: string; how: Extract<PictureLineage['how'], 'edited' | 'reference'> }

/** The stored block of an image a run makes: generated or edited, the images it read as its lineage (the one it changed first). */
export function runPicture(operation: Exclude<ImageOperation, 'upload'>, sessionId: string, sources: readonly RunSource[], at: number): StoredPicture {
  return madePicture({ by: operation === 'edit' ? 'edited' : 'generated' }, sources.map((source) => ({ ref: scratchPictureRef(sessionId, source.imageId), label: source.label, how: source.how })), at)
}

/** What the image's record says about where it came from: its `picture` block, else what its operation implies (older images). */
export function storedPictureOf(meta: Pick<ScratchImageMetadata, 'operation' | 'picture'>): StoredPicture {
  return meta.picture ?? defaultStoredPicture(meta.operation === 'generate' ? 'generated' : meta.operation === 'edit' ? 'edited' : 'derived')
}

const text = (value: unknown) => typeof value === 'string' && value.trim() ? value : null
const count = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value : null

/** Everything about a finished image as a picture; null while it is unfinished or failed. */
export function scratchPictureMetadata(meta: ScratchImageMetadata): PictureMetadata | null {
  if (meta.status !== 'complete' || !meta.image) return null
  const stored = storedPictureOf(meta)
  const ran = meta.operation !== 'upload'
  const ref = scratchPictureRef(meta.session.id, meta.id)
  const references = [meta.referenceImageId, typeof meta.parameters.control_source === 'string' ? meta.parameters.control_source : null]
    .flatMap((imageId) => imageId ? [scratchPictureRef(meta.session.id, imageId)] : [])
  return {
    schema: 'aistudio.picture/1', ref, label: meta.label,
    width: meta.image.width, height: meta.image.height, bytes: meta.image.bytes, contentType: 'image/png', createdAt: meta.finishedAt ?? meta.createdAt,
    ...stored,
    made: ran ? {
      operation: meta.operation, workflow: text(meta.workflow), prompt: text(meta.prompt), negative: text(meta.parameters.negative), model: text(meta.parameters.model) || text(meta.parameters.model_gguf),
      loras: lorasOfParameters(meta.parameters).map((lora) => ({ name: lora.name, strength: lora.strength })),
      seed: count(meta.parameters.seed), steps: count(meta.parameters.steps), references,
      ...meta.origin.by === 'agent' ? { request: meta.origin.request, brief: meta.origin.brief ?? null } : {},
    } : null,
  }
}
