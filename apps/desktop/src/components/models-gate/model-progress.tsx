import { CircleAlert, CircleCheck, CircleDashed, CirclePause, Download, LoaderCircle } from 'lucide-react'
import type { GateModel } from '~/lib/models-gate/types'
import { Progress } from '~/components/ui/progress'
import { duration } from '~/lib/format'
import { cn, formatBytes } from '~/lib/utils'

/** Shared by the models gate's views: the image-inference setup dialog and the plugins page. */
export { formatBytes }

export function isActive(model: GateModel) {
  return model.state === 'downloading' || model.state === 'waiting' || model.state === 'paused'
}

/** 0..1 when weightroom knows the size. */
export function fractionOf(model: GateModel): number | null {
  const progress = model.progress
  if (model.state === 'present') return 1
  if (!progress?.bytesTotal) return null
  return Math.min(1, progress.bytesDone / progress.bytesTotal)
}

const STAGES: Record<string, string> = {
  queued: 'Waiting', resolving: 'Looking it up', preflight: 'Checking', hashing: 'Checking the file', downloading: 'Downloading',
  verifying: 'Verifying', publishing: 'Storing', linking: 'Placing it', done: 'Finishing',
}

/** One short line: what is happening to the model. */
export function stateText(model: GateModel): string {
  const progress = model.progress
  switch (model.state) {
    case 'present': return 'Ready'
    case 'waiting': return 'Waiting for its turn'
    case 'paused': return 'Paused in weightroom'
    case 'missing': return 'Not downloaded yet'
    case 'failed': return 'Download failed'
    case 'unknown': return 'Not checked yet'
    case 'downloading': {
      if (!progress) return 'Downloading'
      const stage = STAGES[progress.stage] ?? 'Downloading'
      const parts = [progress.bytesTotal ? `${formatBytes(progress.bytesDone)} of ${formatBytes(progress.bytesTotal)}` : formatBytes(progress.bytesDone)]
      if (progress.speed > 0 && progress.stage === 'downloading') parts.push(`${formatBytes(progress.speed)}/s`)
      if (progress.eta != null && progress.eta > 0) parts.push(`${duration(progress.eta * 1000)} left`)
      return `${stage} · ${parts.join(' · ')}`
    }
  }
}

export function StateIcon({ model, className }: { model: GateModel; className?: string }) {
  const classes = cn('size-4 shrink-0', className)
  if (model.state === 'present') return <CircleCheck className={cn(classes, 'text-emerald-600 dark:text-emerald-400')} />
  if (model.state === 'downloading') return <LoaderCircle className={cn(classes, 'animate-spin text-primary')} />
  if (model.state === 'waiting') return <Download className={cn(classes, 'text-primary')} />
  if (model.state === 'paused') return <CirclePause className={cn(classes, 'text-amber-600 dark:text-amber-400')} />
  if (model.state === 'failed') return <CircleAlert className={cn(classes, 'text-destructive')} />
  return <CircleDashed className={cn(classes, 'text-muted-foreground')} />
}

/** A model's title, state line and (while it downloads) progress bar. */
export function ModelProgressRow({ model, className, readable = false }: { model: GateModel; className?: string; readable?: boolean }) {
  return <div className={cn('min-w-0', className)}>
    <div className="flex items-center gap-2">
      <StateIcon model={model} />
      <span className={cn('min-w-0 flex-1', readable ? 'break-words text-base' : 'truncate text-ui')}>{model.title}</span>
      {model.state === 'downloading' && fractionOf(model) !== null ? <span className={cn('shrink-0 font-mono tabular-nums text-muted-foreground', readable ? 'text-sm' : 'text-small')}>{Math.floor(fractionOf(model)! * 100)}%</span> : null}
    </div>
    <p className={cn('mt-0.5 pl-6', readable ? 'text-sm leading-relaxed' : 'text-small', model.state === 'failed' ? 'text-destructive' : 'text-muted-foreground')}>{model.state === 'failed' && model.error ? `Download failed: ${model.error}` : stateText(model)}</p>
    {isActive(model) ? <Progress fraction={model.state === 'downloading' ? fractionOf(model) : 0} size="sm" label={`Downloading ${model.title}`} className="mt-1.5 ml-6 w-auto" /> : null}
  </div>
}
