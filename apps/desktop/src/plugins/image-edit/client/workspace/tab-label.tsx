import { useQuery } from '@tanstack/react-query'
import { defineTabLabel } from '~/lib/plugins/tab-label'
import { editBoardsQuery } from '~/plugins/image-edit/client/api'
import { detailSessionQuery } from '~/plugins/image-edit/client/detail-api'
import { imagePlace } from '~/plugins/image-edit/contracts/paths'
import { makeTabRoutes } from '~/plugins/image-edit/make/client/workspace/tab-label'

/** The id of a path in this part of the plugin ('' for the part's own page), or null for another place. */
const placeIn = (part: 'import' | 'bulk' | 'detail', withId: boolean) => (path: string) => {
  const place = imagePlace(path)
  return place.part === part && Boolean(place.id) === withId ? place.id : null
}

/** A board's name. */
const useBoardName = (boardId: string) => useQuery(editBoardsQuery).data?.find((board) => board.id === boardId)?.name

/** A Detail session's name. */
const useSessionName = (sessionId: string) => useQuery(detailSessionQuery(sessionId)).data?.session.name

/** A center tab's label: Image, Make (an engine line, a folder or a session), Import, Bulk, a board's name, Detail, or a session's name. */
export const EditTabLabel = defineTabLabel([
  ...makeTabRoutes,
  { match: placeIn('import', false), fallback: 'Import' },
  { match: placeIn('bulk', true), useName: useBoardName, fallback: 'Edit board' },
  { match: placeIn('bulk', false), fallback: 'Bulk' },
  { match: placeIn('detail', true), useName: useSessionName, fallback: 'Session' },
  { match: placeIn('detail', false), fallback: 'Detail' },
], 'Image')
