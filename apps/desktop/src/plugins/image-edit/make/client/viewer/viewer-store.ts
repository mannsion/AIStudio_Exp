import { useSelector } from '@tanstack/react-store'
import { Store } from '@tanstack/store'

/** The plugin's current image; all owned windows and this reference are cleared on disposal. */
export type ViewerImage = { sessionId: string; imageId: string }

export const viewerStore = new Store<ViewerImage | null>(null)

export const useViewerImage = () => useSelector(viewerStore, (state) => state)

export function showInViewer(image: ViewerImage) {
  viewerStore.setState(() => image)
}
export function clearViewer() { viewerStore.setState(() => null) }

/**
 * The grid's keyboard cursor, per session: which image id has focus right
 * now. Shared by the gallery grid and the floating preview so they keep one
 * cursor (stepping in the preview moves the grid's cursor, and Esc returns
 * to it).
 */
const focusStore = new Store<Record<string, string>>({})

export const useFocusedImageId = (sessionId: string) => useSelector(focusStore, (state) => state[sessionId])

export function setFocusedImageId(sessionId: string, imageId: string | null) {
  focusStore.setState((state) => {
    if (imageId == null) {
      if (!(sessionId in state)) return state
      const { [sessionId]: _dropped, ...rest } = state
      return rest
    }
    return state[sessionId] === imageId ? state : { ...state, [sessionId]: imageId }
  })
}

/**
 * A session gallery's selection (what Delete deletes) and its anchor (where a Shift-click selects from), per session:
 * kept while the app runs, shared by the grid, its toolbar and the viewer, never saved.
 */
export type GallerySelection = { ids: ReadonlySet<string>; anchor: string | null }
const NO_SELECTION: GallerySelection = { ids: new Set(), anchor: null }
const selectionStore = new Store<Record<string, GallerySelection>>({})

export const useGallerySelection = (sessionId: string) => useSelector(selectionStore, (state) => state[sessionId] ?? NO_SELECTION)
/** The selection now (an event handler's read, no subscription). */
export const gallerySelection = (sessionId: string) => selectionStore.state[sessionId] ?? NO_SELECTION

export function setGallerySelection(sessionId: string, imageIds: Iterable<string>, anchor: string | null) {
  const ids = new Set(imageIds)
  selectionStore.setState((state) => {
    const { [sessionId]: _dropped, ...rest } = state
    return ids.size || anchor ? { ...rest, [sessionId]: { ids, anchor } } : rest
  })
}

/** Takes images out of a session's selection (they were deleted). */
export function unselectImages(sessionId: string, imageIds: readonly string[]) {
  const { ids, anchor } = gallerySelection(sessionId)
  const leaving = new Set(imageIds)
  if (![...leaving].some((id) => ids.has(id)) && !(anchor && leaving.has(anchor))) return
  setGallerySelection(sessionId, [...ids].filter((id) => !leaving.has(id)), anchor && leaving.has(anchor) ? null : anchor)
}
