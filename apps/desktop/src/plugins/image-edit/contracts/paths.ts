/**
 * Where the Image plugin's pages live (the plugin id stays `image-edit`): its home `/image`, Make (sessions and folders),
 * Edit › Bulk (boards) and Edit › Detail (sessions), and Import. Routes from before (`/edit`, `/edit/<board>`, Image
 * Scratchpad's `/images/…`) redirect here (the manifest's `legacyRoutes`).
 */
export const IMAGE_HOME = '/image'
export const MAKE_HOME = '/image/make'
export const BULK_HOME = '/image/edit/bulk'
export const DETAIL_HOME = '/image/edit/detail'
export const IMPORT_PAGE = '/image/import'

export const makeSessionPage = (sessionId: string) => `${MAKE_HOME}/${encodeURIComponent(sessionId)}`
export const makeFolderPage = (folderId: string) => `${MAKE_HOME}/folders/${encodeURIComponent(folderId)}`
export const boardPage = (boardId: string) => `${BULK_HOME}/${encodeURIComponent(boardId)}`
export const detailPage = (sessionId: string) => `${DETAIL_HOME}/${encodeURIComponent(sessionId)}`

/** A Make session's page; group 1 is its id, still encoded. */
export const MAKE_SESSION_ROUTE = /^\/image\/make\/(?!folders\/)([^/?#]+)\/?$/
/** A Make folder's page; group 1 is its id, still encoded. */
export const MAKE_FOLDER_ROUTE = /^\/image\/make\/folders\/([^/?#]+)\/?$/
/** A board's page; group 1 is its id, still encoded. */
export const BOARD_ROUTE = /^\/image\/edit\/bulk\/([^/?#]+)\/?$/
/** A Detail session's page; group 1 is its id, still encoded. */
export const DETAIL_ROUTE = /^\/image\/edit\/detail\/([^/?#]+)\/?$/

/** Whether a path is one of Make's pages (its sessions page, a folder or a session). */
export const isMakePath = (pathname: string) => pathname === MAKE_HOME || pathname.startsWith(`${MAKE_HOME}/`)

/** Which part of the plugin a path shows: the home, Make (a session or the sessions), Import, Bulk (a board or the boards) or Detail (a session or the sessions). */
export function imagePlace(pathname: string): { part: 'home' | 'make' | 'import' | 'bulk' | 'detail'; id: string } {
  const path = pathname.split(/[?#]/)[0]!.replace(/\/$/, '')
  if (isMakePath(path)) {
    const session = MAKE_SESSION_ROUTE.exec(path)?.[1]
    return { part: 'make', id: session ? decodeURIComponent(session) : '' }
  }
  const board = BOARD_ROUTE.exec(path)?.[1]
  if (board) return { part: 'bulk', id: decodeURIComponent(board) }
  const session = DETAIL_ROUTE.exec(path)?.[1]
  if (session) return { part: 'detail', id: decodeURIComponent(session) }
  if (path === IMPORT_PAGE) return { part: 'import', id: '' }
  if (path === BULK_HOME) return { part: 'bulk', id: '' }
  if (path === DETAIL_HOME) return { part: 'detail', id: '' }
  return { part: 'home', id: '' }
}
