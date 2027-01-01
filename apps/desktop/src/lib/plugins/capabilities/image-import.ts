import type { ComponentType } from 'react'
import type { DraggedPicture } from '~/lib/pictures/types'
import { createCapability } from '../host/capabilities'

/**
 * Pictures from outside AIStudio come in only through Image › Import (`image-import@1`, provided by the Image plugin). Every
 * other place that takes pictures offers "Add from imports" with this picker (and takes drags from the Import screen); none
 * takes OS files itself any more. `importPage` is where to send the user to bring new pictures in.
 */
export type ImportPickerProps = {
  open: boolean
  onOpenChange(open: boolean): void
  /** the chosen imported pictures, as a drag of them would carry them */
  onPick(pictures: DraggedPicture[]): void
  max?: number
  title: string
  confirmLabel: string
}
export type ImageImportClient = { Picker: ComponentType<ImportPickerProps>; importPage: string }
export const imageImportCapability = createCapability<ImageImportClient>('image-import')
