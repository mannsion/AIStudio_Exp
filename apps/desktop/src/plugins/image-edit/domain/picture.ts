import { lorasOfParameters, type RunParameters } from '~/lib/image-inference/loras'
import { defaultStoredPicture, madePicture } from '~/lib/pictures/carry'
import type { PictureLineage, PictureMetadata, PictureOrigin, PictureRef, StoredPicture } from '~/lib/pictures/types'
import type { DetailReference, DetailRequest, DetailSession, DetailVersion } from '../contracts/detail'
import { detailReferenceRef, detailVersionRef, editPictureRef } from '../contracts/picture'
import type { EditRequest, EditStack, EditVersion } from '../contracts/types'

/**
 * Bulk and Detail pictures as pictures (src/lib/pictures/types.ts), pure: the stored block a run starts a version with, the
 * block an older record reads as, and everything a picture's metadata derives from the record. Server and tests share it.
 */

type Made = Exclude<PictureOrigin, { by: 'imported' }>
type Step = { ref: PictureRef; label: string; how: PictureLineage['how'] }

/** What a run does to its picture: resizing needs no model, everything else is a model editing it. */
const originOf = (operation: string): Made => ({ by: operation === 'resize' ? 'derived' : 'edited' })
const howOf = (operation: string): PictureLineage['how'] => operation === 'resize' ? 'derived' : 'edited'

/** The stored block of a Bulk version a request makes: edited (derived for a resize), the version it starts from first, then the pictures it reads (a reference, a control picture). */
export function editRunPicture(boardId: string, stackId: string, parent: { id: string; label: string }, request: EditRequest, others: readonly { stackId: string; versionId: string; label: string }[], at: number): StoredPicture {
  const reads: Step[] = others.map((other) => ({ ref: editPictureRef(boardId, other.stackId, other.versionId), label: other.label, how: 'reference' }))
  return madePicture(originOf(request.operation), [{ ref: editPictureRef(boardId, stackId, parent.id), label: parent.label, how: howOf(request.operation) }, ...reads], at)
}

/** The Bulk versions (other than its parent) a request reads: its reference and its control picture. */
export function editRequestReads(request: EditRequest): { stackId: string; versionId: string }[] {
  if (request.operation !== 'edit') return []
  return [request.reference, request.control?.picture].flatMap((item) => item ? [{ stackId: item.stackId, versionId: item.versionId }] : [])
}

/** The stored block of a Detail version a request makes: the version it starts from first, then the references it uses (image 2, 3…). */
export function detailRunPicture(sessionId: string, parent: { id: string; label: string }, request: DetailRequest, used: readonly { id: string; name: string }[], at: number): StoredPicture {
  const reads: Step[] = used.map((item) => ({ ref: detailReferenceRef(sessionId, item.id), label: item.name, how: 'reference' }))
  return madePicture(originOf(request.operation), [{ ref: detailVersionRef(sessionId, parent.id), label: parent.label, how: howOf(request.operation) }, ...reads], at)
}

const text = (value: unknown) => typeof value === 'string' && value.trim() ? value : null
const count = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value : null

type Run = { operation: string; prompt: string | null; workflow: string | null; parameters: RunParameters }

/** What an older record without a `picture` block reads as: a resize and an original are derived (nothing known of where from), anything a model ran is edited. */
const fallbackOf = (operation: string) => defaultStoredPicture(operation === 'original' || operation === 'resize' ? 'derived' : 'edited')

/** A Bulk version's stored block (else what an older record reads as). */
export const editVersionStored = (version: Pick<EditVersion, 'operation' | 'picture'>): StoredPicture => version.picture ?? fallbackOf(version.operation)
/** A Detail version's stored block (else what an older record reads as). */
export const detailVersionStored = (version: Pick<DetailVersion, 'operation' | 'picture'>): StoredPicture => version.picture ?? fallbackOf(version.operation)
/** A Detail reference's stored block (else what an older record reads as). */
export const detailReferenceStored = (reference: Pick<DetailReference, 'picture'>): StoredPicture => reference.picture ?? defaultStoredPicture('derived')

/** Everything about a finished picture: its stored block, and how a run made it when one did. */
function metadataOf(input: {
  ref: PictureRef; label: string; image: { width: number; height: number; bytes: number }; createdAt: number
  stored: StoredPicture; run: Run | null
}): PictureMetadata {
  const { stored, run } = input
  return {
    schema: 'aistudio.picture/1', ref: input.ref, label: input.label,
    width: input.image.width, height: input.image.height, bytes: input.image.bytes, contentType: 'image/png', createdAt: input.createdAt,
    ...stored,
    made: run ? {
      operation: run.operation, workflow: text(run.workflow), prompt: run.prompt, negative: text(run.parameters.negative), model: text(run.parameters.model) || text(run.parameters.model_gguf),
      loras: lorasOfParameters(run.parameters).map((lora) => ({ name: lora.name, strength: lora.strength })),
      seed: count(run.parameters.seed), steps: count(run.parameters.steps),
      references: stored.lineage.filter((step) => step.how === 'reference').map((step) => step.ref),
    } : null,
  }
}

const editPrompt = (request: EditRequest) => request.operation === 'edit' || request.operation === 'fill' ? text(request.instruction) : request.operation === 'enhance' ? text(request.prompt) : null
const detailPrompt = (request: DetailRequest) => request.operation === 'edit' ? text(request.instruction) : request.operation === 'enhance' || request.operation === 'decompose' ? text(request.prompt) : null

/** A Bulk version as a picture; null until it is complete. */
export function editVersionMetadata(boardId: string, stack: Pick<EditStack, 'id'>, version: EditVersion): PictureMetadata | null {
  if (version.status !== 'complete' || !version.image) return null
  return metadataOf({
    ref: editPictureRef(boardId, stack.id, version.id), label: version.label, image: version.image, createdAt: version.finishedAt ?? version.createdAt,
    stored: editVersionStored(version),
    run: version.request ? { operation: version.request.operation, prompt: editPrompt(version.request), workflow: version.workflow, parameters: version.parameters } : null,
  })
}

/** A Detail version as a picture; null until it is complete. */
export function detailVersionMetadata(session: Pick<DetailSession, 'id'>, version: DetailVersion): PictureMetadata | null {
  if (version.status !== 'complete' || !version.image) return null
  return metadataOf({
    ref: detailVersionRef(session.id, version.id), label: version.label, image: version.image, createdAt: version.finishedAt ?? version.createdAt,
    stored: detailVersionStored(version),
    run: version.request ? { operation: version.request.operation, prompt: detailPrompt(version.request), workflow: version.workflow, parameters: version.parameters } : null,
  })
}

/** A Detail reference as a picture (named by its `{{name}}`). */
export function detailReferenceMetadata(session: Pick<DetailSession, 'id'>, reference: DetailReference): PictureMetadata {
  return metadataOf({
    ref: detailReferenceRef(session.id, reference.id), label: reference.name, image: reference.image, createdAt: reference.addedAt,
    stored: detailReferenceStored(reference), run: null,
  })
}
