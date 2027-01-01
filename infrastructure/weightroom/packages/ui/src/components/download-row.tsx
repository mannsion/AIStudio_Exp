import { LibraryBig, Pause, Play, RotateCw, Trash2, X } from 'lucide-react'
import type { Job } from '../../../core/src/types.ts'
import { formatBytes } from '../lib/format.ts'
import { useEffect, useState } from 'react'
import { jobPercent, jobProgressText, jobWaitText } from '../lib/status.ts'
import { cn } from '../lib/utils.ts'
import { IconButton } from '../primitives/icon-button.tsx'
import { Progress } from '../primitives/progress.tsx'
import { JobStateBadge } from './status-badge.tsx'

export type DownloadRowProps = {
  job: Job
  onPause?: (id: string) => void
  /** resume a paused job, or retry a failed one */
  onResume?: (id: string) => void
  onCancel?: (id: string) => void
  onRemove?: (id: string) => void
  /** open the record a finished download installed */
  onShowInLibrary?: (modelId: string) => void
  className?: string
}

export function DownloadRow({ job, onPause, onResume, onCancel, onRemove, onShowInLibrary, className }: DownloadRowProps) {
  const { progress } = job
  const active = job.state === 'running' || job.state === 'queued' || job.state === 'paused'
  const finished = job.state === 'done' || job.state === 'failed' || job.state === 'cancelled'
  const installed = job.type === 'download' && job.state === 'done' ? job.modelIds[0] : undefined
  const progressText = jobProgressText(job)
  // a waiting job counts down to its retry, once a second
  const waiting = job.state === 'running' && Boolean(job.progress.wait)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!waiting) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [waiting])
  const waitText = jobWaitText(job, now)

  return (
    <div className={cn('flex flex-col gap-1.5 rounded-md border border-border p-2.5', job.state === 'cancelled' && 'border-dashed bg-muted/30', className)}>
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <p className={cn('truncate text-ui font-medium', job.state === 'cancelled' && 'text-muted-foreground')} title={job.title}>{job.title}</p>
          {progress.current && <p className="truncate text-small text-muted-foreground">{progress.current}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <JobStateBadge job={job} />
          {job.state === 'running' && onPause && <IconButton label="Pause" icon={<Pause />} size="sm" onClick={() => onPause(job.id)} />}
          {job.state === 'paused' && onResume && <IconButton label="Resume" icon={<Play />} size="sm" onClick={() => onResume(job.id)} />}
          {job.state === 'failed' && onResume && <IconButton label="Retry" icon={<RotateCw />} size="sm" onClick={() => onResume(job.id)} />}
          {installed && onShowInLibrary && <IconButton label="Show in library" icon={<LibraryBig />} size="sm" onClick={() => onShowInLibrary(installed)} />}
          {active && onCancel && <IconButton label="Cancel" icon={<X />} size="sm" onClick={() => onCancel(job.id)} />}
          {finished && onRemove && <IconButton label="Remove" icon={<Trash2 />} size="sm" onClick={() => onRemove(job.id)} />}
        </div>
      </div>

      {job.error && job.state !== 'cancelled'
        ? <p className="text-small text-destructive">{job.error}</p>
        : job.state === 'cancelled'
        ? (
          // no bar: a stopped download is not moving, it only says where it stopped
          <p className="text-small text-muted-foreground">
            Cancelled at {formatBytes(progress.bytesDone)}{progress.bytesTotal !== null && ` of ${formatBytes(progress.bytesTotal)}`}
            {jobPercent(job) !== null && ` (${Math.floor(jobPercent(job)!)}%)`}
            {progress.filesTotal !== null && ` · ${progress.filesDone}/${progress.filesTotal} files`}
          </p>
        )
        : (
          <>
            {job.state !== 'done' && <Progress value={job.state === 'queued' ? 0 : jobPercent(job)} />}
            <div className="flex flex-wrap gap-x-3 text-small text-muted-foreground">
              {job.type === 'remove'
                ? <span>{formatBytes(progress.bytesDone)} freed{progress.bytesTotal !== null && ` of ${formatBytes(progress.bytesTotal)}`}</span>
                : <span>{formatBytes(progress.bytesDone)}{progress.bytesTotal !== null && ` / ${formatBytes(progress.bytesTotal)}`}</span>}
              {active && progressText && <span>{progressText}</span>}
              {progress.filesTotal !== null && <span>{progress.filesDone}/{progress.filesTotal} {job.type === 'remove' ? 'items removed' : 'files'}</span>}
            </div>
            {waitText && <p className="text-small text-amber-600 dark:text-amber-400" role="status">{waitText}</p>}
          </>
        )}
    </div>
  )
}
