import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '../events/resources'
import { APP_SCOPE, applying } from '../query-scope'
import { VISION_PICTURE, type VisionBoot, type VisionRecord } from './types'

/**
 * Server functions and queries for vision (src/server/vision/): the boot gate's state, and a picture's record. Paths are
 * workspace store paths of the picture (`images/abc/image.png`); the record sits beside it as `<path>.vision.json`.
 */
const pathSchema = v.strictObject({
  path: v.pipe(v.string(), v.minLength(1), v.maxLength(1024), v.check((path) => !path.replaceAll('\\', '/').split('/').includes('..'), 'The path may not leave the workspace.')),
})

/** The boot gate's state; the first call starts getting the vision service ready. */
export const getVisionBoot = createServerFn({ method: 'GET' }).handler(async (): Promise<VisionBoot> => {
  return (await import('~/server/vision')).visionBoot()
})

/** Starts the boot over after a failure; answers the state it starts from. */
export const retryVisionBoot = createServerFn({ method: 'POST' }).handler(async (): Promise<VisionBoot> => {
  return (await import('~/server/vision')).retryVisionBoot()
})

/** Refreshed by `vision.boot` events (each carries the whole state), never polled. */
export const visionBootQuery = queryOptions({
  queryKey: ['vision-boot'],
  queryFn: () => getVisionBoot(),
  retry: false,
  meta: {
    ...APP_SCOPE, reads: [resources.visionBoot],
    apply: applying<VisionBoot | undefined>((_data, event) => event.topic === 'vision.boot' ? event.payload : undefined),
  },
})

/** The record of one picture of the open workspace, or null when it has none. */
export const readVisionRecord = createServerFn({ method: 'GET' })
  .validator((value: { path: string }) => v.parse(pathSchema, value))
  .handler(async ({ data }): Promise<VisionRecord | null> => {
    const [{ readVision }, { activeFileStore }] = await Promise.all([import('~/server/vision'), import('~/server/workspaces/session')])
    return readVision(activeFileStore(), data.path)
  })

/** The record of a picture; a `vision.attached` event for the same path refetches it. */
export const visionRecordQuery = (path: string) => queryOptions({
  queryKey: ['vision-record', path],
  queryFn: () => readVisionRecord({ data: { path } }),
  meta: { reads: [resources.vision(path)] },
})

/** Reads the picture from the open workspace and analyses it again; answers the new record. */
export const reanalyzeVision = createServerFn({ method: 'POST' })
  .validator((value: { path: string }) => v.parse(pathSchema, value))
  .handler(async ({ data }): Promise<VisionRecord | null> => {
    if (!VISION_PICTURE.test(data.path)) throw new Error('Only PNG, JPEG and WebP pictures are read.')
    const [{ attachVision, readVision }, { activeFileStore, activeWorkspace }, { cleanStorePath }] = await Promise.all([
      import('~/server/vision'), import('~/server/workspaces/session'), import('~/server/storage/file-store'),
    ])
    const store = activeFileStore()
    const path = cleanStorePath(data.path)
    const bytes = await store.read(path, 256 * 1024 * 1024)
    if (!bytes) throw new Error('That picture is not in this workspace.')
    await attachVision([{ store, path, bytes }], { workspaceId: activeWorkspace()?.storeId })
    return readVision(store, path)
  })
