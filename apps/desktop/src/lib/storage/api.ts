import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { APP_SCOPE } from '~/lib/query-scope'
import type { StoragePaths, StorageSettings } from './types'

/** Absolute host path (POSIX, Windows drive or UNC); the server normalizes it. */
const absolutePath = v.pipe(v.string(), v.minLength(1), v.maxLength(4096), v.regex(/^(\/|[A-Za-z]:[\\/]|\\\\)/, 'Use an absolute path.'), v.regex(/^[^\u0000-\u001f]*$/, 'Invalid characters in the path.'))
const optionalPath = v.nullable(absolutePath)

export type StorageCheck = { ok: true; paths: StoragePaths } | { ok: false; path: string; problem: string }

export const getStorageCheck = createServerFn({ method: 'GET' }).handler(async (): Promise<StorageCheck> => (await import('~/server/storage/service')).storage.check())
export const getStoragePaths = createServerFn({ method: 'GET' }).handler(async (): Promise<StoragePaths> => (await import('~/server/storage/service')).storage.paths())
export const getStorageSettings = createServerFn({ method: 'GET' }).handler(async (): Promise<StorageSettings> => (await import('~/server/storage/service')).storage.settings())
export const updateStorageSettings = createServerFn({ method: 'POST' })
  .validator((data: Partial<StorageSettings>) => v.parse(v.strictObject({ workspaces: v.optional(optionalPath), images: v.optional(optionalPath), videos: v.optional(optionalPath) }), data))
  .handler(async ({ data }): Promise<StorageSettings> => (await import('~/server/storage/service')).storage.updateSettings(data))
/** Saves the root for the next start (null: the OS default); moves nothing. */
export const setStorageRoot = createServerFn({ method: 'POST' })
  .validator((data: { root: string | null }) => v.parse(v.strictObject({ root: optionalPath }), data))
  .handler(async ({ data }): Promise<StoragePaths> => (await import('~/server/storage/service')).storage.setRoot(data.root))

export const storageCheckQuery = queryOptions({ queryKey: ['storage-check'], meta: { ...APP_SCOPE }, queryFn: () => getStorageCheck(), retry: false })
export const storagePathsQuery = queryOptions({ queryKey: ['storage-paths'], meta: { ...APP_SCOPE }, queryFn: () => getStoragePaths(), retry: false })
export const storageSettingsQuery = queryOptions({ queryKey: ['storage-settings'], meta: { ...APP_SCOPE }, queryFn: () => getStorageSettings(), retry: false })
