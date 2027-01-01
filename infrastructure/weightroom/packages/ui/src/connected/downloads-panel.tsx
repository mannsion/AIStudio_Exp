import { useClearJobs, useJobAction, useJobs, useRemoveJob } from '../../../react/mod.ts'
import type { Job } from '../../../core/src/types.ts'
import { usePersistentScroll, usePersistentState } from '../lib/persistent-state.ts'
import { Button } from '../primitives/button.tsx'
import { ErrorState } from '../primitives/error-state.tsx'
import { SegmentedControl } from '../primitives/segmented-control.tsx'
import { Spinner } from '../primitives/spinner.tsx'
import { DownloadList } from '../components/download-list.tsx'
import { showInLibrary } from './library-view.tsx'

type JobFilter = 'all' | 'active' | 'finished' | 'failed'

const FILTER_STATES: Record<Exclude<JobFilter, 'all'>, Job['state'][]> = {
  active: ['running', 'queued', 'paused'],
  finished: ['done', 'cancelled'],
  failed: ['failed'],
}

const FILTER_LABEL: Record<JobFilter, string> = { all: 'All', active: 'Active', finished: 'Finished', failed: 'Failed' }

const EMPTY: Record<JobFilter, string> = {
  all: 'Downloads and maintenance jobs will show up here.',
  active: 'Nothing is downloading or waiting.',
  finished: 'No finished jobs.',
  failed: 'No failed jobs.',
}

export type DownloadsPanelProps = {
  /** the host shows its library view; enables "Show in library" on finished downloads */
  onOpenLibrary?: () => void
  className?: string
}

/** Every job (download, verify, views) — filter, pause/resume/retry/cancel/remove, clear every finished one at once — kept live over SSE; the filter and scroll are remembered. */
export function DownloadsPanel({ onOpenLibrary, className }: DownloadsPanelProps) {
  const jobs = useJobs()
  const jobAction = useJobAction()
  const removeJob = useRemoveJob()
  const clearJobs = useClearJobs()
  const [filter, setFilter] = usePersistentState<JobFilter>('downloads.filter', 'all')
  const scrollRef = usePersistentScroll('downloads', { ready: jobs.isSuccess, scope: filter })

  if (jobs.isPending) return <Spinner className={className} />
  if (jobs.isError) return <ErrorState message={jobs.error.message} onRetry={() => jobs.refetch()} className={className} />

  const all = jobs.data ?? []
  const count = (value: JobFilter) => value === 'all' ? all.length : all.filter((job) => FILTER_STATES[value].includes(job.state)).length
  const shown = filter === 'all' ? all : all.filter((job) => FILTER_STATES[filter].includes(job.state))
  const finished = count('finished')

  return (
    <div ref={scrollRef} className={className}>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <SegmentedControl
          value={filter}
          onChange={setFilter}
          options={(Object.keys(FILTER_LABEL) as JobFilter[]).map((value) => ({ value, label: `${FILTER_LABEL[value]} (${count(value)})` }))}
        />
        {finished > 0 && (
          <Button variant="outline" size="sm" className="ml-auto" disabled={clearJobs.isPending} onClick={() => clearJobs.mutate(FILTER_STATES.finished)}
            title="Take every done and cancelled job off this list; the models they installed stay">
            Clear finished ({finished})
          </Button>
        )}
      </div>
      {clearJobs.isError && <ErrorState message={clearJobs.error.message} className="mb-3" />}
      <DownloadList
        jobs={shown}
        emptyDescription={EMPTY[filter]}
        onPause={(id) => jobAction.mutate({ id, action: 'pause' })}
        onResume={(id) => jobAction.mutate({ id, action: 'resume' })}
        onCancel={(id) => jobAction.mutate({ id, action: 'cancel' })}
        onRemove={(id) => removeJob.mutate(id)}
        onShowInLibrary={onOpenLibrary
          ? (id) => {
            showInLibrary(id)
            onOpenLibrary()
          }
          : undefined}
      />
    </div>
  )
}
