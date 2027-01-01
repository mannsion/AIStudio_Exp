import { useQueryClient } from '@tanstack/react-query'
import { ArrowUp, Check, ChevronFirst, ChevronLast, ChevronLeft, ChevronRight, Eye, LoaderCircle, Star, Trash2, X } from 'lucide-react'
import {
  type FocusEvent, forwardRef, memo, type MouseEvent, type ReactNode, useCallback, useEffect, useImperativeHandle, useMemo, useReducer, useRef, useState,
} from 'react'
import { TileTitle } from '~/components/gallery/tile-title'
import { useGridKeys, VirtualGrid, type VirtualGridHandle } from '~/components/gallery/virtual-grid'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import type { ContextMenuItem } from '~/components/ui/context-menu'
import { errorMessage } from '~/lib/format'
import { startPictureDrag } from '~/components/pictures/drag'
import type { DraggedPicture } from '~/lib/pictures/types'
import { draggedScratchImage } from '~/plugins/image-edit/make/client/pictures'
import { useEngines } from '~/lib/catalog/context'
import { usePluginRememberedJson } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import { listScratchImageIds, scratchImageLocationQuery, scratchImagePageQuery, scratchThumbnailUrl } from '~/plugins/image-edit/make/client/api'
import {
  gallerySelection, setFocusedImageId, setGallerySelection, showInViewer, useFocusedImageId, useGallerySelection, useViewerImage,
} from '~/plugins/image-edit/make/client/viewer/viewer-store'
import { firstImageOfRow, TILE_BAR, TILE_GAP } from '~/lib/gallery/window'
import { deletedImages, useDeletedImages } from './delete-images'
import { type GalleryImage, useGalleryPages } from './use-gallery-pages'

export type { GalleryImage } from './use-gallery-pages'

/** What the viewer and metadata windows take. */
export const imageRef = (image: GalleryImage) => ({ sessionId: image.sessionId, imageId: image.id, label: image.label })

/** What a gallery's toolbar asks of it. */
export type GalleryHandle = {
  /** Deletes the selection at once, as Delete does. */
  deleteSelected: () => void
}

/** How long the image being made keeps its cell after its run ends, waiting for the list to have the image. */
const LANDING_MS = 3000
const NO_IDS: ReadonlySet<string> = new Set()

/** What a click on a tile does: selects it alone, adds or removes it (Ctrl/⌘), selects up to it (Shift); a double-click opens it. */
type Activation = 'single' | 'toggle' | 'range' | 'open'

type TileProps = {
  image: GalleryImage
  /** The square's side, px. */
  edge: number
  /** The thumbnail's size, px. */
  thumb: number
  title: string
  current: boolean
  /** The keyboard cursor, while the grid has focus. */
  cursor: boolean
  /** Open in the image viewer. */
  viewing: boolean
  /** Deleted: fading out, a moment before the images after it close up. */
  leaving: boolean
  selected: boolean
  /** The engine tag shown on the tile when the image has an engine (its short name). */
  engineTag?: string
  /** Changes when what `actions` draws changes for every tile. */
  actionsVersion: string
  actions?: (image: GalleryImage) => ReactNode
  onActivate: (image: GalleryImage, how: Activation) => void
  /** What dragging this tile carries: the selection when the tile is in it, else the tile alone. */
  dragItems: (image: GalleryImage) => DraggedPicture[]
  /** Its ✕, last over the top right: deletes it at once. */
  onDelete?: (image: GalleryImage) => void
}

/**
 * One image: a square with the whole image in it (its shape kept, centred), its buttons over the top right while it
 * is open (hovered, or the keyboard cursor with no other tile hovered: app.css `.gallery-tile`), its ✕ last, and a bar
 * below with its title (cut with an ellipsis; a Ctrl-drag reads a long one). Selected, it is outlined and checked.
 * Memoized: a scroll or another tile's change never redraws it.
 */
const GalleryTile = memo(function GalleryTile({ image, edge, thumb, title, current, cursor, viewing, leaving, selected, engineTag, actions, onActivate, dragItems, onDelete }: TileProps) {
  return <div
    data-tile={image.id}
    data-cursor={cursor ? 'true' : undefined}
    data-leaving={leaving ? 'true' : undefined}
    className={cn(
      'gallery-tile relative flex flex-col overflow-hidden rounded-lg border border-border bg-card shadow-xs transition-[translate,scale,opacity,box-shadow,outline-color] duration-150 select-none hover:shadow-md',
      'data-[cursor=true]:-translate-y-0.5 data-[cursor=true]:shadow-lg',
      // deleted: out from under the pointer at once, faded out before the images after it close up (delete-images.ts LEAVE_MS)
      'data-[leaving=true]:pointer-events-none data-[leaving=true]:scale-90 data-[leaving=true]:opacity-0 data-[leaving=true]:duration-100',
      selected && 'bg-primary/10 outline-2 outline-offset-1 outline-primary',
    )}
    style={{ width: edge }}
  >
    <button
      type="button"
      draggable
      aria-label={title}
      onDragStart={(event) => startPictureDrag(event, dragItems(image))}
      onClick={(event) => onActivate(image, event.ctrlKey || event.metaKey ? 'toggle' : event.shiftKey ? 'range' : 'single')}
      onDoubleClick={() => onActivate(image, 'open')}
      className="relative block shrink-0 cursor-pointer bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      style={{ width: edge, height: edge }}
    >
      <img
        src={scratchThumbnailUrl(image.sessionId, image.id, thumb)}
        alt=""
        draggable={false}
        decoding="async"
        // shown once decoded: no half-drawn image, and a cached one shows at once
        ref={(element) => { if (element?.complete && element.naturalWidth) element.dataset.loaded = 'true' }}
        onLoad={(event) => { event.currentTarget.dataset.loaded = 'true' }}
        className="pointer-events-none absolute inset-0 size-full object-contain opacity-0 transition-opacity duration-150 data-[loaded=true]:opacity-100"
      />
    </button>
    {current ? <span className="pointer-events-none absolute top-1.5 left-1.5 flex h-5 items-center gap-1 rounded bg-primary px-1.5 text-[10px] font-medium text-primary-foreground shadow" title="Edits apply to this image"><Star className="size-3 fill-current" />Current</span> : null}
    {engineTag ? <span className="pointer-events-none absolute left-1.5 max-w-[60%] truncate rounded bg-background/80 px-1.5 text-[10px] font-medium text-foreground shadow backdrop-blur" style={{ bottom: TILE_BAR + 6 }} title={image.model ? `${engineTag} · ${image.model}` : engineTag}>{engineTag}</span> : null}
    {selected ? <span className="pointer-events-none absolute right-1.5 flex size-5 items-center justify-center rounded-full bg-primary text-primary-foreground shadow" style={{ bottom: TILE_BAR + 6 }} aria-hidden><Check className="size-3.5" /></span> : null}
    {actions || onDelete ? <div data-grid-own className="tile-reveal absolute top-1.5 right-1.5 flex items-center gap-0.5">
      {actions?.(image)}
      {onDelete ? <Button size="icon-sm" variant="secondary" aria-label={`Delete “${title}”`} title="Delete (Del)" onClick={() => onDelete(image)}
        className="size-6 bg-background/85 text-destructive shadow-sm backdrop-blur hover:bg-destructive hover:text-white"><X className="size-3.5" /></Button> : null}
    </div> : null}
    <div className={cn('flex shrink-0 items-center gap-1.5 border-t border-border/70 px-2 text-[12px] leading-none', viewing && 'bg-accent text-accent-foreground')} style={{ height: TILE_BAR }}>
      {viewing ? <Eye className="size-3 shrink-0 text-sky-500" aria-label="Open in the viewer" /> : null}
      <TileTitle text={title} />
    </div>
  </div>
})

/** A tile whose page has not arrived yet. */
function PendingTile({ edge }: { edge: number }) {
  return <div className="flex animate-pulse flex-col overflow-hidden rounded-lg border border-border bg-card" style={{ width: edge }}>
    <div className="bg-muted/70" style={{ width: edge, height: edge }} />
    <div className="flex items-center border-t border-border/70 px-2" style={{ height: TILE_BAR }}><span className="h-2 w-2/3 rounded bg-muted" /></div>
  </div>
}

const imageKey = (image: GalleryImage) => image.id
const renderPending = ({ edge }: { edge: number }) => <PendingTile edge={edge} />

/** The first cell when it is not an image: the image being made, or what arrived while the gallery was scrolled away. */
function LeadTile({ edge, title, children }: { edge: number; title: string; children: ReactNode }) {
  return <div className="flex flex-col overflow-hidden rounded-lg border border-dashed border-primary/50 bg-primary/5" style={{ width: edge }}>
    <div className="flex min-h-0 items-center justify-center overflow-hidden p-2.5" style={{ width: edge, height: edge }}>{children}</div>
    <div className="flex shrink-0 items-center border-t border-primary/20 px-2 text-[12px] text-muted-foreground" style={{ height: TILE_BAR }}><span className="truncate">{title}</span></div>
  </div>
}

const NO_PLACES: Record<string, string> = {}
const isStringMap = (value: unknown): value is Record<string, string> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

/** Where each session's gallery was scrolled to (the image at its top left), the newest sessions' only. */
function useRememberedPlaces() {
  const [places, setPlaces] = usePluginRememberedJson('images.gallery.places', NO_PLACES, isStringMap)
  const placesRef = useRef(places)
  placesRef.current = places
  const remember = useCallback((key: string, imageId: string | null) => {
    const { [key]: _old, ...rest } = placesRef.current
    if ((_old ?? null) === imageId) return
    setPlaces(Object.fromEntries(Object.entries(imageId ? { ...rest, [key]: imageId } : rest).slice(-50)))
  }, [setPlaces])
  return { places, remember }
}

type GridProps = {
  sessionId: string | null
  query?: string
  /** Only the images made on these engines (ids); none = every engine. */
  engines?: string[]
  /** The tiles' square side, px. */
  edge: number
  /** Titles "session · label" (a gallery of every session). */
  showSessionNames?: boolean
  /** The session's current image, tagged "Current". */
  currentId?: string | null
  /** A picker's picked images (a click picks): outlined and checked. A gallery that deletes keeps its own selection. */
  selectedIds?: ReadonlySet<string>
  /** A tile's buttons, over the top right of its image while it is open (before its ✕). */
  actions?: (image: GalleryImage) => ReactNode
  /** Changes whenever what `actions` draws changes for every tile (a busy session disables some). */
  actionsVersion?: string
  /** A tile's right-click menu (a gallery that deletes adds Delete). */
  menu?: (image: GalleryImage) => ContextMenuItem[]
  /** Opens an image: a double-click or Enter in a gallery that deletes, else a click (a picker's pick) or Enter. */
  onOpen: (image: GalleryImage) => void
  /**
   * Deletes images at once, without asking (delete-images.ts). With it the gallery works like a file manager: a click
   * selects an image (Ctrl/⌘-click adds or removes one, Shift-click selects a range, a click on empty space clears), a
   * double-click or Enter opens one, and Delete deletes.
   */
  onDelete?: (imageIds: string[]) => void
  /** The first cell while the gallery is at its top: the image being made right now. */
  leading?: ReactNode
  leadingTitle?: string
  empty?: ReactNode
  className?: string
  /** The bar below: the images in view and page steps. */
  pager?: boolean
  /** Remember where the gallery was scrolled to, per session, and go back there. */
  remember?: boolean
  /** Bring the image the viewer shows into view, and mark it. */
  followViewer?: boolean
}

/**
 * A gallery: square tiles in a window that scrolls. Only the rows in view and `ui.gallery.overscanRows` above and below
 * them are drawn, and only the pages of images they show are loaded (`useGalleryPages`), so a session of thousands
 * scrolls as smoothly as one of ten; the scrollbar spans the whole list and dragging it anywhere loads that part.
 * Scrolled away from its top, the gallery holds its list as it was (`asOf` its newest image): images arriving meanwhile
 * do not move what it shows, a pill says how many arrived, and back at the top it shows them. The bar below says which
 * images are in view and steps a page at a time; the place is remembered per session.
 *
 * Keys (on the gallery, or anywhere on the page while nothing else has focus): arrows move the cursor (↑/↓ by a row),
 * Page Up/Down a view, Home/End to the ends, Enter opens. With `onDelete`: Space adds or removes the cursor's image,
 * Ctrl+A selects all, Esc clears the selection, and Delete or Backspace deletes the selection (else the cursor's image)
 * at once; the cursor and the selection move on to the image after, so the next Delete takes that one. A tile's ✕
 * deletes its image, the right-click menu's Delete the selection (or the image clicked), the handle's `deleteSelected`
 * the selection (the toolbar).
 */
const NO_ENGINES: string[] = []

export const ScratchImageGrid = forwardRef<GalleryHandle, GridProps>(function ScratchImageGrid({
  sessionId, query = '', engines = NO_ENGINES, edge: asked, showSessionNames, currentId, selectedIds, actions, actionsVersion = '', menu, onOpen, onDelete, leading, leadingTitle = 'Making an image…', empty, className,
  pager = true, remember = false, followViewer = false,
}, ref) {
  const policies = usePolicies()
  const registry = useEngines()
  const queryClient = useQueryClient()
  const { pageCacheMs } = policies.ui.gallery
  const pageSize = policies.images.pageDefault
  const listKey = sessionId ?? 'all'
  const enginesKey = engines.join(',')
  const engineShorts = useMemo(() => new Map(registry.image.map((engine) => [engine.id, engine.short])), [registry])
  /** A session's gallery that deletes: a click selects, and the selection is the session's (viewer-store.ts). */
  const deletes = Boolean(onDelete && sessionId)

  // --- the window: the shared grid measures, fits the tiles across the width and draws the rows in view -------------
  const grid = useRef<VirtualGridHandle>(null)
  /** Whether the gallery has focus (the cursor shows then); a ref, so focus moving never redraws the tiles of the page. */
  const activeRef = useRef(false)

  // --- the list: live at the top, held as it was while scrolled away -----------------------------------------------
  const [held, setHeld] = useState<{ asOf: string; lead: boolean } | null>(null)
  const asOf = held?.asOf ?? null
  const [range, setRange] = useState({ first: 0, last: pageSize - 1 })
  // images deleted a moment ago leave the list at once, before the server has answered
  const deleted = useDeletedImages()
  const data = useGalleryPages({ sessionId, query, engines, pageSize, asOf, first: range.first, last: range.last, gcTime: pageCacheMs, deleted })
  const total = data.total
  // The first cell is the image being made. Its run ends a moment before the list has the image, so the cell stays until
  // the list grows past what it had when the run started (or LANDING_MS passes: a run that made nothing): no tile moves
  // left and back. Worked out while rendering, so no frame shows the gap.
  const runStart = useRef<number | null>(null)
  const landingRef = useRef<{ total: number; until: number } | null>(null)
  if (leading) {
    if (runStart.current === null && total !== null) runStart.current = total
    landingRef.current = null
  } else if (runStart.current !== null) {
    landingRef.current = { total: runStart.current, until: Date.now() + LANDING_MS }
    runStart.current = null
  }
  if (landingRef.current && ((total !== null && total > landingRef.current.total) || Date.now() >= landingRef.current.until)) landingRef.current = null
  const landing = landingRef.current
  const [, redraw] = useReducer((count: number) => count + 1, 0)
  useEffect(() => {
    if (!landing) return
    const timer = setTimeout(redraw, Math.max(0, landing.until - Date.now()))
    return () => clearTimeout(timer)
  }, [landing])
  // live: the image being made (or landing); held: the cell stays reserved when it was there
  const lead = held ? (held.lead ? 1 : 0) : leading || landing ? 1 : 0
  // the list as the grid reads it: its size, and an image when its page is loaded
  const items = { length: total ?? 0, at: (index: number) => data.imageAt(index) }

  // --- where the view is: the images in view, for the bar, the pill and the pages to load ------------------------
  const [topRow, setTopRow] = useState(0)
  const topRowRef = useRef(0)
  const [view, setView] = useState({ first: 0, last: 0 })
  const updateView = useCallback(() => {
    const handle = grid.current
    if (!handle) return
    const { columns, visibleRows, lead: leadCells } = handle.layout()
    const first = firstImageOfRow(topRowRef.current, leadCells, columns)
    const last = (topRowRef.current + visibleRows) * columns - 1 - leadCells
    setView((current) => current.first === first && current.last === last ? current : { first, last })
  }, [])
  // the images the drawn rows show: their pages are the ones loaded
  const onRangeChange = useCallback((first: number, last: number) => {
    setRange((current) => current.first === first && current.last === last ? current : { first, last })
    updateView()
  }, [updateView])
  // the row at the top of the view changed (never on every scroll event)
  const onTopRowChange = useCallback((row: number) => {
    topRowRef.current = row
    setTopRow(row)
    updateView()
  }, [updateView])

  // a new list (another session or filter) starts live, at its top
  useEffect(() => {
    setHeld(null)
    grid.current?.scrollToTop()
  }, [listKey, query, enginesKey])

  const { places, remember: rememberPlace } = useRememberedPlaces()
  const latest = useRef({ data, lead, held, leading: lead > 0, total, asOf })
  latest.current = { data, lead, held, leading: lead > 0, total, asOf }
  const rememberTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  /** Whether the remembered place was brought back (or given up: the user scrolled first). */
  const restored = useRef(false)
  /** Holds the list as it is now (its newest image), the loaded pages carried over so nothing reloads. */
  const hold = useCallback(() => {
    const { data, leading } = latest.current
    const newest = data.pages.get(0)?.images[0]?.id
    if (!newest) return
    for (const [pageIndex, page] of data.pages) {
      queryClient.setQueryData(scratchImagePageQuery(sessionId, query, pageSize, newest, pageIndex, engines).queryKey, { ...page, newer: 0 })
    }
    setHeld({ asOf: newest, lead: leading })
  }, [queryClient, sessionId, query, pageSize, engines])
  useEffect(() => {
    const element = grid.current?.element()
    if (!element) return
    // on each scroll event (cheap: a state that changes only when the list is held or let go); never waiting for a frame,
    // which a hidden page never draws
    const update = () => {
      const handle = grid.current
      if (!handle) return
      const { held } = latest.current
      const top = element.scrollTop
      const stride = handle.layout().edge + TILE_BAR + TILE_GAP
      // the user scrolled first: the remembered place is not brought back over it
      if (top > 0) restored.current = true
      const atTop = top < stride / 2
      if (atTop && held) setHeld(null)
      else if (!atTop && !held) hold()
      if (remember && sessionId) {
        if (rememberTimer.current) clearTimeout(rememberTimer.current)
        // once the scrolling stops, with what is loaded by then (a jump's pages arrive after its last scroll)
        rememberTimer.current = setTimeout(() => {
          const { data, lead } = latest.current
          const { edge, columns } = handle.layout()
          const rowHeight = edge + TILE_BAR + TILE_GAP
          const offset = element.scrollTop
          if (offset < rowHeight / 2) { rememberPlace(sessionId, null); return }
          const image = data.imageAt(firstImageOfRow(Math.floor(offset / rowHeight), lead, columns))
          if (image) rememberPlace(sessionId, image.id)
        }, 400)
      }
    }
    element.addEventListener('scroll', update, { passive: true })
    return () => {
      element.removeEventListener('scroll', update)
      if (rememberTimer.current) clearTimeout(rememberTimer.current)
    }
  }, [hold, remember, rememberPlace, sessionId])

  /** Scrolls an image's row into view (`start`: to the top); a cursor key, the viewer, a remembered place. */
  const scrollToImage = useCallback((index: number, align: 'auto' | 'start' = 'auto') => { grid.current?.scrollToIndex(index, align) }, [])

  // back to the remembered place once the list and the place are known (remembered values arrive a moment after the
  // page): held at its newest image, its row at the top; a scroll of the user's own first gives it up
  const place = sessionId ? places[sessionId] : undefined
  useEffect(() => {
    if (!remember || restored.current || total === null || !sessionId || !place) return
    restored.current = true
    void queryClient.fetchQuery(scratchImageLocationQuery(sessionId, place, query, null, engines)).then((found) => {
      if (found.index === null || found.index < (grid.current?.layout().columns ?? 1)) return
      hold()
      setTimeout(() => scrollToImage(found.index!, 'start'), 0)
    }, () => {})
  }, [remember, total, sessionId, place, query, engines, queryClient, hold, scrollToImage])

  // --- the keyboard cursor: an image id shared with the viewer, the newest image until a key or a click sets it -----
  const storedFocus = useFocusedImageId(sessionId ?? '')
  const focusedId = storedFocus ?? data.imageAt(0)?.id ?? null
  const focusedIndex = focusedId ? data.indexOf(focusedId) : null
  const [pendingCursor, setPendingCursor] = useState<number | null>(null)
  // a key moved the cursor onto a page still loading: it lands once the page is there
  useEffect(() => {
    if (pendingCursor === null || !sessionId) return
    const image = data.imageAt(pendingCursor)
    if (image) { setFocusedImageId(sessionId, image.id); setPendingCursor(null) }
  })
  /** Brings an image into view: from the loaded pages, else asked of the server (an image far away, the viewer's). */
  const reveal = useCallback((imageId: string) => {
    const index = latest.current.data.indexOf(imageId)
    if (index !== null) { scrollToImage(index); return }
    void queryClient.fetchQuery(scratchImageLocationQuery(sessionId, imageId, query, asOf, engines)).then((found) => {
      if (found.index !== null) scrollToImage(found.index)
    }, () => {})
  }, [queryClient, sessionId, query, engines, asOf, scrollToImage])
  // the cursor stays in view as it moves (keys, the viewer stepping); on opening, the remembered place decides
  const seenFocus = useRef(storedFocus)
  useEffect(() => {
    if (storedFocus && storedFocus !== seenFocus.current) reveal(storedFocus)
    seenFocus.current = storedFocus
  }, [storedFocus]) // eslint-disable-line react-hooks/exhaustive-deps
  // the image the viewer opens (from the agent's chat too) comes into view and is marked
  const viewing = useViewerImage()
  const viewingId = followViewer && sessionId && viewing?.sessionId === sessionId ? viewing.imageId : null
  const seenViewing = useRef(viewingId)
  useEffect(() => {
    if (viewingId && viewingId !== seenViewing.current) reveal(viewingId)
    seenViewing.current = viewingId
  }, [viewingId]) // eslint-disable-line react-hooks/exhaustive-deps

  // --- the selection (a gallery that deletes: the session's, shared with its toolbar; a picker: its picks) ----------
  const selection = useGallerySelection(sessionId ?? '')
  const selected = deletes ? selection.ids : selectedIds ?? NO_IDS

  /** Every image id the list shows (newest first, the deleted ones left out): select-all, a far Shift-click. */
  const listIds = async (): Promise<string[]> => {
    const ids = await listScratchImageIds({ data: { sessionId, query, asOf: latest.current.asOf, engines } })
    const gone = deletedImages()
    return ids.filter((id) => !gone[id])
  }
  /** The images from one to another, both included, in the list's order: from the loaded pages, else the whole list. */
  const between = async (fromId: string, toId: string): Promise<string[] | null> => {
    const from = data.indexOf(fromId), to = data.indexOf(toId)
    if (from !== null && to !== null) {
      const gone = deletedImages()
      const ids: string[] = []
      let whole = true
      for (let index = Math.min(from, to); index <= Math.max(from, to) && whole; index++) {
        const image = data.imageAt(index)
        if (!image) whole = false
        else if (!gone[image.id]) ids.push(image.id)
      }
      if (whole) return ids
    }
    const all = await listIds()
    const a = all.indexOf(fromId), b = all.indexOf(toId)
    return a < 0 || b < 0 ? null : all.slice(Math.min(a, b), Math.max(a, b) + 1)
  }
  /** A click's selection: the image alone, the image added or removed, or everything from the anchor up to it. */
  const select = (imageId: string, how: 'single' | 'toggle' | 'range') => {
    if (!sessionId) return
    const { ids, anchor } = gallerySelection(sessionId)
    if (how === 'toggle') {
      const next = new Set(ids)
      if (!next.delete(imageId)) next.add(imageId)
      setGallerySelection(sessionId, next, imageId)
    } else if (how === 'range' && anchor && anchor !== imageId) {
      // an anchor no longer in the list (deleted): the image alone
      void between(anchor, imageId).then((found) => setGallerySelection(sessionId, found ?? [imageId], found ? anchor : imageId), () => {})
    } else {
      setGallerySelection(sessionId, [imageId], imageId)
    }
  }
  /** Ctrl+A: every image of the list (from the loaded pages when they hold it all, else asked of the server). */
  const selectAll = () => {
    if (!sessionId || total === null) return
    const gone = deletedImages()
    const ids: string[] = []
    for (let index = 0; index < total; index++) {
      const image = data.imageAt(index)
      if (!image) {
        void listIds().then((all) => setGallerySelection(sessionId, all, all[0] ?? null), () => {})
        return
      }
      if (!gone[image.id]) ids.push(image.id)
    }
    setGallerySelection(sessionId, ids, ids[0] ?? null)
  }

  // --- deleting: at once, the cursor and the selection moving on ----------------------------------------------------
  /** The image that takes the place of `doomed` once they go: the first one after them still shown, else the last before. */
  const nextAfter = (doomed: ReadonlySet<string>): GalleryImage | null => {
    if (total === null) return null
    const gone = deletedImages()
    let first = Infinity, last = -1
    for (const id of doomed) {
      const index = data.indexOf(id)
      if (index !== null) { first = Math.min(first, index); last = Math.max(last, index) }
    }
    if (last < 0) return null
    /** The image at `index` when it stays: null when it goes too, undefined when its page is not loaded. */
    const staying = (index: number): GalleryImage | null | undefined => {
      const image = data.imageAt(index)
      if (!image) return undefined
      return doomed.has(image.id) || gone[image.id] ? null : image
    }
    for (let index = last + 1; index < total; index++) {
      const image = staying(index)
      if (image === undefined) break
      if (image) return image
    }
    for (let index = first - 1; index >= 0; index--) {
      const image = staying(index)
      if (image === undefined) break
      if (image) return image
    }
    return null
  }
  /**
   * Deletes images (`onDelete`) and moves on. `walk` (Delete, the toolbar, the menu: the selection or the cursor's image):
   * the cursor goes to the image after them, which becomes the selection when there was one, so the next Delete takes
   * it. A tile's ✕ moves the cursor only off its own image. The viewer moves on when it showed one of them.
   */
  const remove = (imageIds: readonly string[], walk: boolean) => {
    if (!onDelete || !sessionId || !imageIds.length) return
    const doomed = new Set(imageIds)
    const next = nextAfter(doomed)
    if (walk || (focusedId !== null && doomed.has(focusedId))) setFocusedImageId(sessionId, next?.id ?? null)
    if (walk && gallerySelection(sessionId).ids.size) setGallerySelection(sessionId, next ? [next.id] : [], next?.id ?? null)
    if (next && viewing?.sessionId === sessionId && doomed.has(viewing.imageId)) showInViewer({ sessionId, imageId: next.id })
    // the keys go on arriving here (the tile that had them is going)
    grid.current?.focus()
    onDelete([...doomed])
  }
  /** A tile's click: a gallery that deletes selects (a double-click opens), a picker picks; the cursor moves there. */
  const activate = (image: GalleryImage, how: Activation) => {
    if (sessionId) setFocusedImageId(sessionId, image.id)
    if (!deletes) {
      if (how !== 'open') onOpen(image)
      return
    }
    // the keys work right away, on the gallery
    grid.current?.focus()
    if (how === 'open') onOpen(image)
    else select(image.id, how)
  }

  // --- keys: the shared grid keys, with this gallery's own cursor, selection and deleting -------------------------
  /** A key moved the cursor: onto a loaded image, else it lands once its page is there. */
  const onCursor = useCallback((target: number) => {
    const next = latest.current.data.imageAt(target)
    if (next && sessionId) setFocusedImageId(sessionId, next.id)
    else setPendingCursor(target)
  }, [sessionId])
  // the cursor's image only once the cursor shows (a first key on the page just brings it up)
  const pointedImage = () => activeRef.current && focusedIndex !== null ? data.imageAt(focusedIndex) : undefined
  const onKeyDown = useGridKeys({
    grid,
    count: total ?? 0,
    cursorIndex: focusedIndex,
    onCursor,
    onOpen: (index) => { const image = data.imageAt(index); if (image) onOpen(image) },
    onToggle: deletes ? () => { const image = pointedImage(); if (image) select(image.id, 'toggle') } : undefined,
    onDelete: deletes && sessionId ? () => {
      const chosen = [...gallerySelection(sessionId).ids]
      const pointed = pointedImage()
      if (chosen.length) remove(chosen, true)
      else if (pointed) remove([pointed.id], true)
    } : undefined,
    onSelectAll: deletes ? selectAll : undefined,
    onClear: deletes && sessionId ? () => setGallerySelection(sessionId, [], null) : undefined,
    hasSelection: deletes && selection.ids.size > 0,
    // keys also reach a visible gallery that deletes when nothing else has focus (the page itself), never ones meant for an input
    global: deletes,
  })

  /** A click on the empty space between the tiles clears the selection (not on a tile or a button, nor the scrollbar). */
  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    if (!deletes || !sessionId || event.ctrlKey || event.metaKey || event.shiftKey) return
    const element = event.currentTarget
    if ((event.target as HTMLElement).closest('[data-tile], button, a, input') || event.clientX >= element.getBoundingClientRect().left + element.clientWidth) return
    if (gallerySelection(sessionId).ids.size) setGallerySelection(sessionId, [], null)
  }

  // --- right-click: one menu for the gallery, for the tile under the pointer ----------------------------------------
  const [menuFor, setMenuFor] = useState<{ image: GalleryImage; count: number } | null>(null)
  const onContextMenu = (event: MouseEvent<HTMLDivElement>) => {
    const id = (event.target as HTMLElement).closest<HTMLElement>('[data-tile]')?.dataset.tile
    const index = id ? data.indexOf(id) : null
    const image = index !== null ? data.imageAt(index) : undefined
    if (!(menu || deletes) || !image) { event.preventDefault(); return }
    let count = 1
    if (deletes && sessionId) {
      // as in a file manager: the menu is for the selection when the image is in it, else the image becomes the selection
      setFocusedImageId(sessionId, image.id)
      const { ids } = gallerySelection(sessionId)
      if (ids.has(image.id)) count = ids.size
      else setGallerySelection(sessionId, [image.id], image.id)
    }
    setMenuFor({ image, count })
  }

  // --- tiles: stable callbacks, so a tile redraws only when its own props change ------------------------------------
  const handlers = useRef({ activate, remove, click: onClick, contextMenu: onContextMenu })
  handlers.current = { activate, remove, click: onClick, contextMenu: onContextMenu }
  const actionsRef = useRef(actions)
  actionsRef.current = actions
  const renderActions = useCallback((image: GalleryImage) => actionsRef.current?.(image), [])
  // dragging a selected tile drags the whole selection (a file manager's way); anything else drags the tile alone
  const dragItems = useCallback((image: GalleryImage): DraggedPicture[] => {
    const ids = sessionId ? gallerySelection(sessionId).ids : NO_IDS
    const picked = ids.has(image.id) && ids.size > 1 ? [...ids] : [image.id]
    return picked.map((id) => draggedScratchImage({ sessionId: image.sessionId, imageId: id, label: id === image.id ? image.label : `Image ${id.slice(0, 8)}` }))
  }, [sessionId])
  const onActivate = useCallback((image: GalleryImage, how: Activation) => handlers.current.activate(image, how), [])
  const onTileDelete = useCallback((image: GalleryImage) => handlers.current.remove([image.id], false), [])
  useImperativeHandle(ref, () => ({
    deleteSelected: () => { if (sessionId) handlers.current.remove([...gallerySelection(sessionId).ids], true) },
  }), [sessionId])
  // the grid's handlers, one identity for its whole life
  const rootProps = useMemo(() => ({
    onKeyDown,
    onClick: (event: MouseEvent<HTMLDivElement>) => handlers.current.click(event),
    onContextMenu: (event: MouseEvent<HTMLDivElement>) => handlers.current.contextMenu(event),
    onFocus: () => { activeRef.current = true },
    onBlur: (event: FocusEvent<HTMLDivElement>) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) activeRef.current = false },
  }), [onKeyDown])
  /** The menu's items for its image, and Delete for what it is about (no question asked, as everywhere). */
  const menuItems = useMemo((): ContextMenuItem[] => {
    if (!menuFor) return []
    const items = menu?.(menuFor.image) ?? []
    if (!deletes || !sessionId) return items
    const { image, count } = menuFor
    return [...items, ...(items.length ? [null] : []), {
      label: count > 1 ? `Delete ${count} images` : 'Delete', icon: Trash2, hint: 'Del', destructive: true,
      onSelect: () => handlers.current.remove(count > 1 ? [...gallerySelection(sessionId).ids] : [image.id], true),
    }]
  }, [menuFor, menu, deletes, sessionId])

  // --- pages: where the view is, and a page's step ------------------------------------------------------------------
  const shownFirst = Math.min(total ?? 0, view.first)
  const shownLast = Math.min((total ?? 0) - 1, view.last)
  const page = Math.floor(shownFirst / pageSize)
  const pageCount = Math.max(1, Math.ceil((total ?? 0) / pageSize))
  const goToPage = (target: number) => {
    const clamped = Math.min(pageCount - 1, Math.max(0, target))
    if (clamped === 0) grid.current?.scrollToTop(true)
    else scrollToImage(clamped * pageSize, 'start')
  }

  const failed = data.error && total === null

  const renderLead = ({ edge }: { edge: number }) => held
    ? <LeadTile edge={edge} title={leading ? leadingTitle : data.newer ? `${data.newer} new` : 'New images show here'}>
        {leading ?? (data.newer ? <Button size="sm" variant="secondary" onClick={() => grid.current?.scrollToTop(true)}><ArrowUp className="size-3.5" />Show</Button> : null)}
      </LeadTile>
    : <LeadTile edge={edge} title={leading ? leadingTitle : 'Saving the image…'}>{leading ?? <LoaderCircle className="size-5 animate-spin text-muted-foreground" />}</LeadTile>

  return <div className={cn('relative flex min-h-0 flex-col', className)}>
    <VirtualGrid
      items={items}
      getKey={imageKey}
      edge={asked}
      lead={lead}
      renderLead={renderLead}
      loading={total === null}
      cursorKey={focusedId}
      empty={empty}
      notice={failed ? <ErrorLine variant="inline" message={errorMessage(data.error)} className="p-4" /> : undefined}
      onRangeChange={onRangeChange}
      onTopRowChange={onTopRowChange}
      gridRef={grid}
      menu={menu || deletes ? menuItems : undefined}
      label="Images"
      rootProps={rootProps}
      renderPending={renderPending}
      renderItem={(image, cell) => <GalleryTile
        image={image}
        edge={cell.edge}
        thumb={cell.thumb}
        title={showSessionNames ? `${image.sessionName} · ${image.label}` : image.label}
        current={image.id === currentId}
        cursor={cell.cursor}
        viewing={image.id === viewingId}
        leaving={deleted[image.id] === 'leaving'}
        selected={selected.has(image.id)}
        engineTag={image.engine ? engineShorts.get(image.engine) ?? image.engine : undefined}
        actionsVersion={actionsVersion}
        actions={actions ? renderActions : undefined}
        onActivate={onActivate}
        dragItems={dragItems}
        onDelete={deletes ? onTileDelete : undefined}
      />}
    />
    {held && (data.newer > 0 || leading) && topRow > 0
      ? <button type="button" onClick={() => grid.current?.scrollToTop(true)}
          className="absolute top-2 left-1/2 z-10 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-border bg-popover/95 px-3 py-1 text-small shadow-lg backdrop-blur hover:bg-accent">
          {data.newer ? <><ArrowUp className="size-3.5" />{data.newer} new {data.newer === 1 ? 'image' : 'images'}</> : <><LoaderCircle className="size-3.5 animate-spin" />Making an image</>}
        </button>
      : null}
    {pager && total && !failed ? <div className="flex h-8 shrink-0 items-center gap-1 border-t border-border px-3 text-small text-muted-foreground">
      <span className="tabular-nums">{shownFirst + 1}–{Math.max(shownFirst + 1, shownLast + 1)} of {total}</span>
      <span className="flex-1" />
      {pageCount > 1 ? <>
        <Button size="icon-sm" variant="ghost" aria-label="First page" title="First page (Home)" disabled={page === 0} onClick={() => goToPage(0)}><ChevronFirst className="size-3.5" /></Button>
        <Button size="icon-sm" variant="ghost" aria-label="Previous page" title="Previous page" disabled={page === 0} onClick={() => goToPage(page - 1)}><ChevronLeft className="size-3.5" /></Button>
        <span className="min-w-24 text-center tabular-nums">Page {page + 1} of {pageCount}</span>
        <Button size="icon-sm" variant="ghost" aria-label="Next page" title="Next page" disabled={page >= pageCount - 1} onClick={() => goToPage(page + 1)}><ChevronRight className="size-3.5" /></Button>
        <Button size="icon-sm" variant="ghost" aria-label="Last page" title="Last page (End)" disabled={page >= pageCount - 1} onClick={() => goToPage(pageCount - 1)}><ChevronLast className="size-3.5" /></Button>
      </> : null}
    </div> : null}
  </div>
})
