import { CircleCheck, Clock, Download, LibraryBig, LoaderCircle, Pause, Play, RotateCw, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { ModelStatus } from '../../../core/src/status.ts'
import { jobPercent, jobPhase, jobProgressText } from '../lib/status.ts'
import { cn } from '../lib/utils.ts'
import { Button } from '../primitives/button.tsx'
import { IconButton } from '../primitives/icon-button.tsx'
import { Progress } from '../primitives/progress.tsx'

export type DownloadActionProps = {
  /** from the server (jobs + installed records), never guessed locally */
  status: ModelStatus
  /** the download request is on its way: shown as queued, and nothing can be clicked twice */
  starting?: boolean
  /** what has to finish before it can download (e.g. reading the files' headers): shown live on the button, with the time it has taken */
  waiting?: string | null
  /** why it cannot download (e.g. no files selected): shown under the button */
  blocked?: string | null
  onDownload?: () => void
  onPause?: (jobId: string) => void
  onResume?: (jobId: string) => void
  onCancel?: (jobId: string) => void
  onShowInLibrary?: (modelId: string) => void
  className?: string
}

/**
 * The primary action for one version, following its status: Download → Queued → Downloading 42%
 * (with progress, pause, cancel) → Installed (and Show in library); Paused → Resume; Failed →
 * Retry download with the error.
 */
/** Seconds since `since` changed to a value, ticking while it is set. */
function useSeconds(since: string | null | undefined) {
  const [start, setStart] = useState(() => Date.now())
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!since) return
    const begun = Date.now()
    setStart(begun)
    setNow(begun)
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [since])
  return Math.max(0, Math.floor((now - start) / 1000))
}

export function DownloadAction({ status, starting, waiting, blocked, onDownload, onPause, onResume, onCancel, onShowInLibrary, className }: DownloadActionProps) {
  const pending = status.state === 'available' && !starting ? waiting : null
  const seconds = useSeconds(pending)
  if (status.state === 'available') {
    return (
      <div className={cn('flex max-w-sm flex-col items-end gap-1.5', className)}>
        <Button onClick={onDownload} disabled={Boolean(starting || pending || blocked || !onDownload)}>
          {starting ? <Clock /> : pending ? <LoaderCircle className="animate-spin" /> : <Download />}
          {starting ? 'Queued' : pending ? 'Preparing…' : 'Download'}
        </Button>
        {pending
          ? <p role="status" className="text-right text-small text-muted-foreground">{pending}{seconds >= 1 ? ` · ${seconds}s` : ''}</p>
          : blocked ? <p className="text-right text-small text-muted-foreground">{blocked}</p> : null}
      </div>
    )
  }

  if (status.state === 'installed') {
    return (
      <div className={cn('flex items-center gap-2', className)}>
        <Button variant="outline" disabled>
          <CircleCheck />
          Installed
        </Button>
        {onShowInLibrary && (
          <Button variant="ghost" onClick={() => onShowInLibrary(status.modelIds[0])}>
            <LibraryBig />
            Show in library
          </Button>
        )}
      </div>
    )
  }

  const { job } = status
  if (status.state === 'failed') {
    return (
      <div className={cn('flex max-w-sm flex-col items-end gap-1.5', className)}>
        <Button onClick={() => onResume?.(job.id)} disabled={!onResume}>
          <RotateCw />
          Retry download
        </Button>
        {job.error && <p className="text-right text-small text-destructive">{job.error}</p>}
      </div>
    )
  }

  const percent = jobPercent(job)
  const progress = jobProgressText(job)
  return (
    <div className={cn('flex w-80 max-w-full flex-col gap-1.5 rounded-md border border-border p-2.5', className)}>
      <div className="flex items-center gap-1.5">
        <p className="min-w-0 flex-1 truncate text-ui font-medium" title={progress}>
          {jobPhase(job)}
          {progress && <span className="font-normal text-muted-foreground"> {progress}</span>}
        </p>
        {status.state === 'downloading' && onPause && <IconButton label="Pause" icon={<Pause />} size="sm" onClick={() => onPause(job.id)} />}
        {status.state === 'paused' && onResume && <Button size="sm" onClick={() => onResume(job.id)}><Play />Resume</Button>}
        {onCancel && <IconButton label="Cancel" icon={<X />} size="sm" onClick={() => onCancel(job.id)} />}
      </div>
      <Progress value={status.state === 'queued' ? 0 : percent} />
      {job.progress.current && <p className="truncate text-small text-muted-foreground" title={job.progress.current}>{job.progress.current}</p>}
    </div>
  )
}
