/** Sound plugin routes, kept in one place so the tree, home, tabs and links never drift. */
export const SOUND_HOME = '/sound'
export const SOUND_MAKE = '/sound/make'
export const SOUND_VOICES = '/sound/voices'

export const soundFolderPage = (folderId: string) => `${SOUND_MAKE}/folders/${encodeURIComponent(folderId)}`
export const soundSessionPage = (sessionId: string) => `${SOUND_MAKE}/${encodeURIComponent(sessionId)}`

export type SoundPlace =
  | { part: 'home' }
  | { part: 'make'; folderId?: string; sessionId?: string }
  | { part: 'voices' }
  | { part: 'none' }

export function soundPlace(pathname: string): SoundPlace {
  const path = pathname.split('?')[0] ?? ''
  if (path === SOUND_HOME) return { part: 'home' }
  if (path === SOUND_VOICES || path.startsWith(`${SOUND_VOICES}/`)) return { part: 'voices' }
  if (path === SOUND_MAKE) return { part: 'make' }
  if (path.startsWith(`${SOUND_MAKE}/folders/`)) {
    const id = decodeURIComponent(path.slice(`${SOUND_MAKE}/folders/`.length).split('/')[0] ?? '')
    return id ? { part: 'make', folderId: id } : { part: 'make' }
  }
  if (path.startsWith(`${SOUND_MAKE}/`)) {
    const id = decodeURIComponent(path.slice(`${SOUND_MAKE}/`.length).split('/')[0] ?? '')
    return id ? { part: 'make', sessionId: id } : { part: 'make' }
  }
  return { part: 'none' }
}
