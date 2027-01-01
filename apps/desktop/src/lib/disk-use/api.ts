import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { DockerDisk } from '../../../../../infrastructure/conductor/contracts/docker-images'
import { APP_SCOPE } from '~/lib/query-scope'
import type { MeasureStatus, ModelLibrarySummary, RemovalResult, RemovalTarget } from './types'

/** Settings › Disk use. Measuring runs on the server on demand; the page polls its status. */

export const startDiskMeasure = createServerFn({ method: 'POST' }).handler(async (): Promise<MeasureStatus> => (await import('~/server/disk-use/service')).diskUse.start())
export const getDiskMeasure = createServerFn({ method: 'GET' }).handler(async (): Promise<MeasureStatus> => (await import('~/server/disk-use/service')).diskUse.status())

export const getDockerDisk = createServerFn({ method: 'GET' }).handler(async (): Promise<DockerDisk> => (await import('~/server/conductor/disk')).dockerDisk())

export const getModelLibrarySummary = createServerFn({ method: 'GET' }).handler(async (): Promise<ModelLibrarySummary> => {
  try {
    const { weightroom } = await import('~/server/weightroom/client')
    const report = await weightroom().storage()
    return { ok: true, home: report.home, measuredAt: report.measuredAt, total: report.totals.home, models: report.totals.models, metadata: report.totals.metadata, leftovers: report.totals.leftovers, records: report.records.length + report.hidden.count, disk: report.disk }
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : 'Weightroom did not answer.' }
  }
})

const path = v.pipe(v.string(), v.minLength(1), v.maxLength(4096))
const target = v.variant('kind', [
  v.strictObject({ kind: v.literal('docker-image'), ref: v.pipe(v.string(), v.minLength(1), v.maxLength(512)) }),
  v.strictObject({ kind: v.literal('build-cache') }),
  v.strictObject({ kind: v.literal('character'), workspaceId: v.pipe(v.string(), v.minLength(1), v.maxLength(80)), id: v.pipe(v.string(), v.minLength(1), v.maxLength(80)) }),
  v.strictObject({ kind: v.literal('former-root'), path }),
])

/** One removal; the server finds the thing again in a fresh listing and refuses what it does not list as removable. */
export const removeDiskItem = createServerFn({ method: 'POST' })
  .validator((data: { target: RemovalTarget }) => v.parse(v.strictObject({ target }), data))
  .handler(async ({ data }): Promise<RemovalResult> => (await import('~/server/disk-use/service')).diskUse.remove(data.target))

/** Polls once a second while a measurement runs. */
export const diskMeasureQuery = queryOptions({
  queryKey: ['disk-use', 'measure'], meta: { ...APP_SCOPE }, queryFn: () => getDiskMeasure(), retry: false,
  refetchInterval: (query) => query.state.data?.state === 'running' ? 1000 : false, refetchOnWindowFocus: false,
})
export const dockerDiskQuery = queryOptions({ queryKey: ['disk-use', 'docker'], meta: { ...APP_SCOPE }, queryFn: () => getDockerDisk(), retry: false, refetchOnWindowFocus: false, staleTime: Infinity })
export const modelLibraryQuery = queryOptions({ queryKey: ['disk-use', 'models'], meta: { ...APP_SCOPE }, queryFn: () => getModelLibrarySummary(), retry: false, refetchOnWindowFocus: false, staleTime: Infinity })
