import { useQuery } from '@tanstack/react-query'
import type { TabLabelRoute } from '~/lib/plugins/tab-label'
import { imagePlace, MAKE_HOME } from '~/plugins/image-edit/contracts/paths'
import { imageSessionsQuery } from '~/plugins/image-edit/make/client/api'
import { useImageLibrary } from '~/plugins/image-edit/make/client/library/hooks'
import { pageItem, parseTreeItem } from '~/plugins/image-edit/make/client/library/tree'

/** The id of the folder page a path shows. */
function folderId(path: string): string | null {
  const page = pageItem(path.split('?')[0]!)
  const target = page ? parseTreeItem(page) : null
  return target?.kind === 'folder' ? target.id : null
}

/** Make's center-tab labels (the Image plugin's label puts them first): a folder's or a session's name, or Make. */
export const makeTabRoutes: readonly TabLabelRoute[] = [
  {
    match: (path) => folderId(path),
    useName: (id) => useImageLibrary().data?.folders.find((folder) => folder.id === id)?.name,
    fallback: 'Folder',
  },
  {
    match: (path) => { const place = imagePlace(path); return place.part === 'make' && place.id ? place.id : null },
    useName: (sessionId) => useQuery(imageSessionsQuery).data?.find((session) => session.id === sessionId)?.name,
    fallback: 'Image session',
  },
  { match: (path) => path.split(/[?#]/)[0]!.replace(/\/$/, '') === MAKE_HOME ? '' : null, fallback: 'Make' },
]
