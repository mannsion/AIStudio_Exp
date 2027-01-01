import { Hand, LoaderCircle, Play, Square } from 'lucide-react'
import { memo, useCallback, useMemo, useState } from 'react'
import { Button } from '~/components/ui/button'
import { driveLine, driveNext } from '../../domain/drive'
import { useTakeWheel } from '../page/toolbar'
import { useJobs, useRunning, useScripts } from '../state/hooks'

/**
 * The drive card in Bit's panel (its `banner` slot), there whenever a drive is set or work of the script is queued or running, so a
 * Stop is always in reach even while Bit has no turn running: what happens now in words with its real numbers (the drive's step,
 * the piece being made with its percent, how many wait) and a red Stop that stops everything of the script. Halted: the reason,
 * Go on (the same drive from where it stands) and Take the wheel. No drive and no work: nothing.
 */
export const DriveCard = memo(function DriveCard() {
  const { session, items, view, actions } = useScripts()
  const running = useRunning()
  const jobs = useJobs()
  const [takeWheel, sending] = useTakeWheel()
  const [stopping, setStopping] = useState(false)
  const drive = session?.drive ?? null
  const halted = drive?.halted ?? null

  // the drive's next step, as the State says it
  const line = useMemo(() => {
    if (!session || !drive || halted) return null
    try { return driveLine(driveNext(session, items, running, { adult: view?.adultContent === true })) } catch { return null }
  }, [session, drive, halted, items, running, view?.adultContent])

  // the work of the script: the piece being made first, with its job's own percent
  const work = useMemo(() => {
    const making = items.filter((item) => item.state === 'queued' || item.state === 'running')
    const withJob = making.map((item) => ({ item, job: jobs.find((one) => one.ownerId === item.id || one.outputId === item.id) ?? null }))
    const now = withJob.find((one) => one.job && one.job.phase !== 'queued') ?? withJob[0] ?? null
    const percent = now?.job?.progress && now.job.progress.unit !== 'bytes' && now.job.progress.max > 0 ? Math.round(Math.min(1, now.job.progress.value / now.job.progress.max) * 100) : null
    return { count: making.length, now, percent, waiting: Math.max(0, making.length - 1) }
  }, [items, jobs])

  const stop = useCallback(async () => {
    setStopping(true)
    try { await actions.stopAll() } finally { setStopping(false) }
  }, [actions])
  const goOn = useCallback(() => { void actions.change({ type: 'drive.resume' }) }, [actions])

  if (!session || (!drive && !work.count)) return null
  const doing = work.now ? `${work.now.job?.stage && work.now.job.stage !== work.now.item.label ? `${work.now.item.label}: ${work.now.job.stage}` : work.now.item.label}${work.percent !== null ? `, ${work.percent}%` : ''}` : null
  return <section aria-label="What the drive does" data-scripts="drive-card"
    className={`mx-2 mt-2 rounded-md border px-3 py-2 text-small ${halted ? 'border-destructive/40 bg-destructive/10' : 'border-border bg-muted/30'}`}>
    {halted
      ? <p className="break-words text-destructive"><span className="font-medium">The drive halted:</span> {halted}</p>
      : drive
      ? <p className="break-words"><span className="font-medium">Bit is making:</span> {drive.goal}{drive.endless ? ' (keeps going until you stop it)' : ''}</p>
      : <p className="font-medium">Work of this script</p>}
    {line ? <p className="mt-1 break-words text-muted-foreground">{line}</p> : null}
    {doing
      ? <p className="mt-1 flex items-center gap-1.5 text-muted-foreground tabular-nums">
        <LoaderCircle aria-hidden className="size-3 shrink-0 animate-spin text-primary" />
        <span className="min-w-0 flex-1 truncate" title={doing}>{doing}</span>
        {work.waiting ? <span className="shrink-0">{work.waiting} more waiting</span> : null}
      </p>
      : null}
    <div className="mt-2 flex flex-wrap items-center gap-1.5">
      {halted
        ? <>
          <Button size="sm" variant="default" onClick={goOn} title="The same drive goes on from where it stands: what halted it is made again" className="gap-1.5"><Play className="size-3.5" />Go on</Button>
          <Button size="sm" variant="outline" disabled={sending} onClick={() => void takeWheel()} title="Clears the halted drive: the script is yours again" className="gap-1.5"><Hand className="size-3.5" />Take the wheel</Button>
        </>
        : null}
      {!halted || work.count
        ? <Button size="sm" variant="destructive" disabled={stopping} onClick={() => void stop()} title="Stops everything of this script: the drive, Bit and every drawing, frame, take and film queued or running" className="gap-1.5">
          <Square className="size-3.5" />Stop
        </Button>
        : null}
    </div>
  </section>
})
