import { type QueryKey, useQueries } from '@tanstack/react-query'
import { useRef } from 'react'
import { scratchImagePageQuery } from '~/plugins/image-edit/make/client/api'
import type { ScratchImagePage } from '~/plugins/image-edit/make/contracts/types'
import { pagesFor } from '~/lib/gallery/window'
import type { DeletedImages } from './delete-images'

export type GalleryImage = ScratchImagePage['images'][number]

/** Two page keys of one list and page that differ at most in their snapshot (scratchImagePageQuery: its 5th part). */
const samePage = (a: QueryKey, b: QueryKey) => a.length === b.length && a.every((part, index) => index === 4 || part === b[index])

const NONE: DeletedImages = {}
const NO_ENGINES: string[] = []

/**
 * The pages of a gallery list that a view needs: those holding images `first`–`last` (the first page while none of the
 * list is in view: its size unknown, the list empty, or the view past its end), each its own query. A page that leaves the view is no longer watched and is forgotten
 * `gcTime` later, so only what is near the view stays loaded; a page whose snapshot (`asOf`) changes keeps showing what
 * it had until its new one arrives. Images `deleted` here and gone are left out of the list at once (every image after
 * one moves up a place), before the server has answered and until the pages are read again without them.
 */
export function useGalleryPages(options: { sessionId: string | null; query: string; engines?: string[]; pageSize: number; asOf: string | null; first: number; last: number; gcTime: number; deleted?: DeletedImages }) {
  const { sessionId, query, engines = NO_ENGINES, pageSize, asOf, first, last, gcTime, deleted = NONE } = options
  // the size of the list from the last answer, kept per list so its pages can be clamped before the next one arrives
  const known = useRef<{ list: string; total: number } | null>(null)
  // how many gone images the loaded pages still held last time: the view reaches that much further into the list (a
  // page at most, so a whole list deleted at once never has every page read before the server answers)
  const goneBefore = useRef(0)
  const list = JSON.stringify([sessionId, query, engines, pageSize, asOf])
  const total = known.current?.list === list ? known.current.total : null
  // with nothing of the list in view (not known yet, empty, or the view past its end after deletions) the first page is
  // watched: its answer says how big the list is now
  const inView = total === null ? [] : pagesFor(first, last + Math.min(goneBefore.current, pageSize), pageSize, total)
  const indexes = inView.length ? inView : [0]
  const results = useQueries({
    queries: indexes.map((pageIndex) => {
      const base = scratchImagePageQuery(sessionId, query, pageSize, asOf, pageIndex, engines)
      return {
        ...base,
        gcTime,
        placeholderData: (previous: ScratchImagePage | undefined, previousQuery: { queryKey: QueryKey } | undefined) =>
          previousQuery && samePage(previousQuery.queryKey, base.queryKey) ? previous : undefined,
      }
    }),
  })
  const pages = new Map<number, ScratchImagePage>()
  // the first answer of this snapshot (not a placeholder), and the first error
  const answer = results.find((result) => result.data && !result.isPlaceholderData)?.data ?? null
  const error = results.find((result) => result.error)?.error ?? null
  results.forEach((result, position) => { if (result.data) pages.set(indexes[position], result.data) })
  if (answer) known.current = { list, total: answer.total }
  const placeholder = pages.values().next().value as ScratchImagePage | undefined
  // where the gone images still are in the loaded pages (the server's list), in order
  const gone: number[] = []
  for (const [pageIndex, page] of pages) page.images.forEach((image, at) => { if (deleted[image.id] === 'gone') gone.push(pageIndex * pageSize + at) })
  gone.sort((a, b) => a - b)
  goneBefore.current = gone.length
  /** Where the image shown at `index` is in the server's list: past every gone image up to it. */
  const place = (index: number) => {
    let at = index
    for (const spot of gone) {
      if (spot > at) break
      at++
    }
    return at
  }
  const listed = answer?.total ?? total ?? placeholder?.total ?? null
  return {
    /** How many images the list shows; null until the first answer. */
    total: listed === null ? null : Math.max(0, listed - gone.length),
    /** With a snapshot, how many images arrived since. */
    newer: answer?.newer ?? 0,
    error,
    /** The image at a position of the list, when its page is loaded. */
    imageAt: (index: number): GalleryImage | undefined => {
      const at = place(index)
      return pages.get(Math.floor(at / pageSize))?.images[at % pageSize]
    },
    /** Where a loaded image is in the list (null for a gone one). */
    indexOf: (id: string): number | null => {
      if (deleted[id] === 'gone') return null
      for (const [pageIndex, page] of pages) {
        const found = page.images.findIndex((image) => image.id === id)
        if (found < 0) continue
        const at = pageIndex * pageSize + found
        return at - gone.filter((spot) => spot < at).length
      }
      return null
    },
    /** The loaded pages, by index (the server's list: gone images included). */
    pages,
  }
}
