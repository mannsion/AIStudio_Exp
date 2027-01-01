import type { DetailReference, DetailVersion } from '~/plugins/image-edit/contracts/detail'
import { DETAIL_MAX_REFERENCES } from '~/plugins/image-edit/contracts/detail'
import { instructionReferences, nameFromLabel } from '~/plugins/image-edit/domain/detail'

export const isWorking = (version: DetailVersion) => version.status === 'queued' || version.status === 'running'
export const isFailed = (version: DetailVersion) => version.status === 'failed' || version.status === 'cancelled'
export const sizeText = (version: DetailVersion) => version.image ? `${version.image.width}×${version.image.height}` : ''

/** What an instruction uses: the references it names (image 2, 3… in this order), the names that match none, and whether it is over the limit (the server's own rules, domain/detail.ts). */
export function checkInstruction(text: string, references: readonly DetailReference[]) {
  const { used, unknown } = instructionReferences(text, references)
  return { used, unknown, over: used.length > DETAIL_MAX_REFERENCES }
}

/** A reference name made from a label, as the server makes them ("Camera: back view" → "camera-back-view"). */
export const wordName = (label: string) => nameFromLabel(label)
