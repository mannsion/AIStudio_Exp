import { createCapability } from '../host/capabilities'

/** One version of an Image Edit board's picture, as other code may read it (the edit agent's attachments). */
export type EditImageReference = { boardId: string; stackId: string; versionId: string }
export type EditImageDescription = { boardName: string; stackName: string; label: string; operation: string; width: number; height: number; original: boolean }
export type ImageEditServer = {
  describe(reference: EditImageReference): Promise<EditImageDescription | null>
  readImage(reference: EditImageReference): Promise<Uint8Array | null>
}
export const imageEditServerCapability = createCapability<ImageEditServer>('image-edit')
