import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '~/lib/events/resources'
import { withTabSession } from '~/lib/session/tab-session'
import { IMPORT_ROOT, importIdSchema, importPictureUrl, type ImportQueueState, type ImportSummary } from '~/plugins/image-edit/contracts/import'

/** Server functions and queries for Image › Import (src/plugins/image-edit/server/import/). */
const backend = async () => {
  const [{ importStore }, { importJobs }] = await Promise.all([import('~/plugins/image-edit/server/import/store'), import('~/plugins/image-edit/server/import/queue')])
  return { store: importStore, jobs: importJobs }
}
const idsRequest = v.strictObject({ ids: v.pipe(v.array(importIdSchema), v.minLength(1), v.maxLength(100000)) })

export type ImportView = { pictures: ImportSummary[]; queue: ImportQueueState }

/** Every imported picture (newest first) and the queue; pictures a restart left pending are picked up first. */
export const getImports = createServerFn({ method: 'GET' }).handler(async (): Promise<ImportView> => {
  const { store, jobs } = await backend()
  await jobs.resume()
  const [pictures, queue] = await Promise.all([store.list(), jobs.state()])
  return { pictures, queue }
})

/** Failed pictures go back to the queue. */
export const retryImports = createServerFn({ method: 'POST' })
  .validator((value: { ids: string[] }) => v.parse(idsRequest, value))
  .handler(async ({ data }) => {
    const { jobs } = await backend()
    await jobs.retry(data.ids)
    return { ok: true as const }
  })

/** Removes pictures; their queued or running work stops first. */
export const removeImports = createServerFn({ method: 'POST' })
  .validator((value: { ids: string[] }) => v.parse(idsRequest, value))
  .handler(async ({ data }) => {
    const { store, jobs } = await backend()
    await jobs.cancel(data.ids)
    return { removed: await store.remove(data.ids) }
  })

/** Stops queued and running work (these pictures, or all); they become failed and can be retried. Also the plugin's cleanup when it is disabled. */
export const cancelImportWork = createServerFn({ method: 'POST' })
  .validator((value: { ids?: string[] } | undefined) => v.parse(v.optional(v.strictObject({ ids: v.optional(v.array(importIdSchema)) })), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const { jobs } = await backend()
    return { cancelled: await jobs.cancel(data?.ids) }
  })

/** The list and queue; the files under `import/` changing (every status, vision and judge write) refetches it. */
export const importsQuery = queryOptions({
  queryKey: ['imports'],
  queryFn: () => getImports(),
  meta: { reads: [resources.files('workspace', `${IMPORT_ROOT}/`)] },
})

/** A picture as this tab fetches it (the tab session rides along); `thumb` for a thumbnail. */
export const importImageUrl = (id: string, thumb?: number) => withTabSession(importPictureUrl(id, thumb))
