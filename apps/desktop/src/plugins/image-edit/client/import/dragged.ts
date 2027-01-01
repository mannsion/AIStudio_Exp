import type { DraggedPicture } from '~/lib/pictures/types'
import type { ImportSummary } from '~/plugins/image-edit/contracts/import'
import { importRef } from '~/plugins/image-edit/domain/import'
import { importImageUrl } from './api'

/** An imported picture as a drag (or the picker) carries it; `metadata` when the caller has it at hand. */
export const draggedImport = (item: Pick<ImportSummary, 'id' | 'name'>, metadata?: DraggedPicture['metadata']): DraggedPicture => ({
  ref: importRef(item.id), label: item.name, thumbnailUrl: importImageUrl(item.id, 256), ...(metadata ? { metadata } : {}),
})
