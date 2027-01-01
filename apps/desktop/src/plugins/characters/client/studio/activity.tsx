import { ChevronDown, ChevronRight, ScrollText } from 'lucide-react'
import { memo, useState } from 'react'
import { Modal } from '~/components/ui/modal'
import { Progress } from '~/components/ui/progress'
import { dateTime, duration } from '~/lib/format'
import { useNow } from '~/lib/hooks/use-now'
import { cn } from '~/lib/utils'
import { STAGE_LABELS, type Run, type Step } from '../../contracts/types'
import { activity, elapsed, LANE_LABELS, RUN_STATUS_LABELS } from '../../domain/view'
import { RUN_DOT, STATE_TEXT, StatusDot } from '../status'

const LANE_TONE: Record<Step['lane'], string> = {
  app: 'bg-muted text-muted-foreground', comfyui: 'bg-violet-500/15 text-violet-700 dark:text-violet-300', engine: 'bg-sky-500/15 text-sky-700 dark:text-sky-300',
  anatomy: 'bg-rose-500/15 text-rose-700 dark:text-rose-300', vision: 'bg-teal-500/15 text-teal-700 dark:text-teal-300',
}

export function LaneChip({ lane }: { lane: Step['lane'] }) {
  return <span className={cn('inline-flex w-16 shrink-0 justify-center rounded px-1 py-0.5 text-[10px] font-medium', LANE_TONE[lane])}>{LANE_LABELS[lane]}</span>
}

function StepTime({ step }: { step: Step }) {
  const now = useNow(step.status === 'running')
  const ms = elapsed(step, now)
  return <span className="w-14 shrink-0 text-right text-[10px] text-muted-foreground tabular-nums">{ms === null ? '' : duration(ms)}</span>
}

const StepLine = memo(function StepLine({ step, onOpen }: { step: Step; onOpen: (step: Step) => void }) {
  const state = RUN_DOT[step.status]
  return <li>
    <button type="button" onClick={() => onOpen(step)} title="Details: the log, the job and any error"
      className="flex w-full items-center gap-2 rounded px-1.5 py-1 text-left outline-none hover:bg-accent/60 focus-visible:ring-2 focus-visible:ring-ring/50">
      <LaneChip lane={step.lane} />
      <span className="w-44 shrink-0 truncate text-small">{step.label}</span>
      <span className={cn('min-w-0 flex-1 truncate text-[10px]', step.error ? 'text-destructive' : 'text-muted-foreground')}>{step.error ?? step.note}</span>
      {step.status === 'running'
        ? <span className="flex w-28 shrink-0 items-center gap-1.5">
          <Progress fraction={step.progress} size="sm" label={step.label} />
          {step.progress !== null ? <span className="text-[10px] tabular-nums">{Math.round(step.progress * 100)}%</span> : null}
        </span>
        : null}
      <StepTime step={step} />
      <span className={cn('flex w-20 shrink-0 items-center justify-end gap-1 text-[10px]', STATE_TEXT[state])}><StatusDot state={state} />{RUN_STATUS_LABELS[step.status]}</span>
    </button>
  </li>
})

/** One step's details: what it did, its job, its log and its error. */
function StepDetails({ step, onClose }: { step: Step; onClose: () => void }) {
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title={step.label} icon={ScrollText} width="lg"
    description={`${LANE_LABELS[step.lane]} · ${RUN_STATUS_LABELS[step.status]}${step.startedAt ? ` · started ${dateTime(step.startedAt)}` : ''}`}>
    {step.note ? <p className="text-small">{step.note}</p> : null}
    {step.error ? <p role="alert" className="rounded-md bg-destructive/10 px-3 py-2 text-small text-destructive">{step.error}</p> : null}
    <dl className="grid grid-cols-[8rem_1fr] gap-x-3 gap-y-1 text-small">
      <dt className="text-muted-foreground">Job</dt><dd className="font-mono text-[11px] break-all">{step.jobId ?? 'Done in the app (no job)'}</dd>
      <dt className="text-muted-foreground">Took</dt><dd className="tabular-nums">{step.startedAt ? duration(elapsed(step, Date.now()) ?? 0) : 'Not started'}</dd>
    </dl>
    <div>
      <h3 className="mb-1 text-small font-medium">Log</h3>
      {step.log.length
        ? <pre className="max-h-80 overflow-auto rounded-md bg-muted/50 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap">{step.log.join('\n')}</pre>
        : <p className="text-small text-muted-foreground">Nothing was printed.</p>}
    </div>
  </Modal>
}

function RunHeader({ run, open, onToggle }: { run: Run; open: boolean; onToggle: () => void }) {
  const now = useNow(run.status === 'running')
  const ms = elapsed(run, now)
  const Chevron = open ? ChevronDown : ChevronRight
  return <button type="button" onClick={onToggle} aria-expanded={open}
    className="sticky top-0 z-10 flex w-full items-center gap-2 bg-background/95 px-1.5 py-1 text-left text-[11px] font-medium backdrop-blur outline-none hover:text-foreground">
    <Chevron className="size-3 text-muted-foreground" />
    <StatusDot state={RUN_DOT[run.status]} />
    <span>{STAGE_LABELS[run.stage]} run · {dateTime(run.createdAt)}</span>
    <span className="font-normal text-muted-foreground">{run.by === 'bit' ? 'by Bit' : 'by you'} · {RUN_STATUS_LABELS[run.status]}{ms !== null ? ` · ${duration(ms)}` : ''}</span>
    {run.error ? <span className="min-w-0 truncate font-normal text-destructive">{run.error}</span> : null}
  </button>
}

/**
 * The activity of the selected stage: every step of every run, newest run first (the newest open, the others folded until opened),
 * each with its lane, label, note, progress or time and state; a click shows its log, job and error. Live while a run works.
 */
export const Activity = memo(function Activity({ runs }: { runs: readonly Run[] }) {
  const [opened, setOpened] = useState<Record<string, boolean>>({})
  const [details, setDetails] = useState<Step | null>(null)
  const groups = activity(runs)
  // the open step's newest copy, so its log follows the run
  const shown = details ? groups.flatMap((group) => group.steps).find((step) => step.id === details.id) ?? details : null
  if (!groups.length) return <p className="p-3 text-small text-muted-foreground">Nothing has run on this stage yet. Its steps show here while it runs.</p>
  return <div className="h-full min-h-0 overflow-y-auto px-1.5 pb-1.5">
    {groups.map(({ run, steps }, index) => {
      const open = opened[run.id] ?? index === 0
      return <section key={run.id}>
        <RunHeader run={run} open={open} onToggle={() => setOpened((last) => ({ ...last, [run.id]: !open }))} />
        {open
          ? steps.length
            ? <ol>{steps.map((step) => <StepLine key={step.id} step={step} onOpen={setDetails} />)}</ol>
            : <p className="px-6 py-1 text-[11px] text-muted-foreground">{run.status === 'queued' ? 'Waiting for the stage before it.' : 'No steps were recorded.'}</p>
          : null}
      </section>
    })}
    {shown ? <StepDetails step={shown} onClose={() => setDetails(null)} /> : null}
  </div>
})
