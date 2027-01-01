/**
 * Where the Video plugin's pages live: its home `/video`, Scratch's sessions, H3Test's sessions (a Scratch session of kind 'test'), Scripts' sessions and the Library. The old route
 * `/video/<session>` redirects to Scratch (the manifest's `legacyRoutes`).
 */
export const VIDEO_HOME = '/video'
export const SCRATCH_HOME = '/video/scratch'
export const H3TEST_HOME = '/video/h3test'
export const SCRIPTS_HOME = '/video/scripts'
export const LIBRARY_PAGE = '/video/library'

export const scratchPage = (sessionId: string) => `${SCRATCH_HOME}/${encodeURIComponent(sessionId)}`
export const h3testPage = (sessionId: string) => `${H3TEST_HOME}/${encodeURIComponent(sessionId)}`
export const scriptsPage = (sessionId: string) => `${SCRIPTS_HOME}/${encodeURIComponent(sessionId)}`

/** A scratch session's page; group 1 is its id, still encoded. */
export const SCRATCH_ROUTE = /^\/video\/scratch\/([^/?#]+)\/?$/
/** An H3Test session's page; group 1 is its id, still encoded. */
export const H3TEST_ROUTE = /^\/video\/h3test\/([^/?#]+)\/?$/
/** A Scripts session's page; group 1 is its id, still encoded. */
export const SCRIPTS_ROUTE = /^\/video\/scripts\/([^/?#]+)\/?$/

/** Which part of the plugin a path shows: the home, Scratch, H3Test or Scripts (a session or the sessions), or the Library. */
export function videoPlace(pathname: string): { part: 'home' | 'scratch' | 'h3test' | 'scripts' | 'library'; id: string } {
  const path = pathname.split(/[?#]/)[0]!.replace(/\/$/, '')
  const session = SCRATCH_ROUTE.exec(path)?.[1]
  if (session) return { part: 'scratch', id: decodeURIComponent(session) }
  const test = H3TEST_ROUTE.exec(path)?.[1]
  if (test) return { part: 'h3test', id: decodeURIComponent(test) }
  const script = SCRIPTS_ROUTE.exec(path)?.[1]
  if (script) return { part: 'scripts', id: decodeURIComponent(script) }
  if (path === SCRATCH_HOME) return { part: 'scratch', id: '' }
  if (path === H3TEST_HOME) return { part: 'h3test', id: '' }
  if (path === SCRIPTS_HOME) return { part: 'scripts', id: '' }
  if (path === LIBRARY_PAGE) return { part: 'library', id: '' }
  return { part: 'home', id: '' }
}
