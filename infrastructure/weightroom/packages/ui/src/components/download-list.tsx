import type { Job } from '../../../core/src/types.ts'
import { cn } from '../lib/utils.ts'
import { EmptyState } from '../primitives/empty-state.tsx'
import { DownloadRow, type DownloadRowProps } from './download-row.tsx'

export type DownloadListProps = Pick<DownloadRowProps, 'onPause' | 'onResume' | 'onCancel' | 'onRemove' | 'onShowInLibrary'> & {
  jobs: Job[]
  /** what an empty list says (e.g. for a filter) */
  emptyTitle?: string
  emptyDescription?: string
  className?: string
}

export function DownloadList({
  jobs, emptyTitle = 'No jobs', emptyDescription = 'Downloads and maintenance jobs will show up here.', className, ...actions
}: DownloadListProps) {
  if (jobs.length === 0) return <EmptyState title={emptyTitle} description={emptyDescription} className={className} />
  return (
    <div className={cn('flex flex-col gap-2', className)}>
      {jobs.map((job) => <DownloadRow key={job.id} job={job} {...actions} />)}
    </div>
  )
}
