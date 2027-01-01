import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '../events/resources'
import { withTabSession } from '../session/tab-session'
import { pictureKey, type PictureMetadata, type PictureRef } from './types'

/**
 * Server functions and queries for any plugin's picture (src/server/pictures/): its metadata (refreshed by
 * `picture.changed`), a new vision run, and the URL of its PNG or thumbnail (`/api/pictures/<source>/<ref>`).
 */
const refSchema = v.strictObject({
  source: v.pipe(v.string(), v.minLength(1), v.maxLength(64), v.regex(/^[a-z][a-z0-9-]*$/, 'Not a picture source.')),
  ref: v.pipe(v.string(), v.minLength(1), v.maxLength(1024)),
})

/** One picture's metadata from whichever plugin keeps it, or null when it is gone or unfinished. */
export const getPictureMetadata = createServerFn({ method: 'GET' })
  .validator((value: { source: string; ref: string }) => v.parse(refSchema, value))
  .handler(async ({ data }): Promise<PictureMetadata | null> => {
    const [{ pictureMetadata }, { activeFileStore }] = await Promise.all([import('~/server/pictures'), import('~/server/workspaces/session')])
    return pictureMetadata(activeFileStore(), data)
  })

/** Runs vision on the picture again and answers its new metadata. */
export const reanalyzePicture = createServerFn({ method: 'POST' })
  .validator((value: { source: string; ref: string }) => v.parse(refSchema, value))
  .handler(async ({ data }): Promise<PictureMetadata | null> => {
    const [{ pictureAdapter, readPicture }, { attachVision }, { activeFileStore, activeWorkspace }] = await Promise.all([
      import('~/server/pictures'), import('~/server/vision'), import('~/server/workspaces/session'),
    ])
    const store = activeFileStore()
    const path = pictureAdapter(data.source)?.pathOf(data)
    const found = path ? await readPicture(store, data) : null
    if (!path || !found) throw new Error('That picture is gone.')
    await attachVision([{ store, path, bytes: found.png }], { workspaceId: activeWorkspace()?.storeId })
    return pictureAdapter(data.source)!.metadata(store, data)
  })

/** Has the picture judge describe a picture again (or for the first time, when no judge was set before); answers its metadata. */
export const rejudgePicture = createServerFn({ method: 'POST' })
  .validator((value: { source: string; ref: string }) => v.parse(refSchema, value))
  .handler(async ({ data }): Promise<PictureMetadata | null> => {
    const [{ pictureAdapter, readPicture, updatePicture }, { judgePicture }, { activeFileStore, activeWorkspace }] = await Promise.all([
      import('~/server/pictures'), import('~/server/judging/picture'), import('~/server/workspaces/session'),
    ])
    const store = activeFileStore()
    const workspaceId = activeWorkspace()?.storeId
    const found = await readPicture(store, data)
    if (!found || !workspaceId) throw new Error('That picture is gone.')
    await updatePicture(store, data, { judge: { state: 'pending', at: Date.now() } }, workspaceId)
    const judge = await judgePicture(found.png, { workspaceId, purpose: data.source === 'import' ? 'Image import' : 'Pictures' })
    await updatePicture(store, data, { judge }, workspaceId)
    return pictureAdapter(data.source)!.metadata(store, data)
  })

/** A picture's metadata; a `picture.changed` event for it refetches. */
export const pictureMetadataQuery = (ref: PictureRef) => queryOptions({
  queryKey: ['picture-metadata', pictureKey(ref)],
  queryFn: () => getPictureMetadata({ data: { source: ref.source, ref: ref.ref } }),
  meta: { reads: [resources.picture(pictureKey(ref))] },
})

/** The URL of a picture's PNG, or with `thumb` (an edge in pixels) a thumbnail of it; carries the tab session. */
export function pictureUrl(ref: PictureRef, thumb?: number): string {
  return withTabSession(`/api/pictures/${encodeURIComponent(ref.source)}/${encodeURIComponent(ref.ref)}${thumb ? `?thumb=${Math.round(thumb)}` : ''}`)
}
