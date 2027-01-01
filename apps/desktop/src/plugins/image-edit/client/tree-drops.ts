import type { PluginHost } from '~/lib/plugins/host/contracts'
import type { DraggedPicture } from '~/lib/pictures/types'
import { addPictures } from './api'
import { addDetailPictures } from './detail-api'
import { fromElsewhere } from '~/lib/pictures/drag'

const BOARD_ITEM = 'board:'
const SESSION_ITEM = 'detail:'

/**
 * Pictures dropped on a tree row of the Image plugin (the tree contribution's `dropPictures`): a board row adds them to that
 * board, a Detail session row adds them as its references. The pages refetch on the files this writes, so nothing is
 * invalidated here. Rows that take no pictures are ignored; a failure is thrown for the tree to show.
 */
export async function dropOnImageTree(_host: PluginHost, itemId: string | null, items: DraggedPicture[]): Promise<void> {
  if (!itemId || !items.length) return
  // a picture dropped back onto its own board or shelf stays where it is
  if (itemId.startsWith(BOARD_ITEM)) {
    const boardId = itemId.slice(BOARD_ITEM.length)
    const pictures = fromElsewhere(items, { sources: ['edit-version'], container: boardId }).map((item) => item.ref)
    if (pictures.length) await addPictures({ data: { boardId, pictures } })
  } else if (itemId.startsWith(SESSION_ITEM)) {
    const sessionId = itemId.slice(SESSION_ITEM.length)
    const pictures = fromElsewhere(items, { sources: ['detail-reference'], container: sessionId }).map((item) => item.ref)
    if (pictures.length) await addDetailPictures({ data: { sessionId, pictures, role: 'reference' } })
  }
}
