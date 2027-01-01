import { Play, RotateCcw, Square } from 'lucide-react'
import { memo } from 'react'
import { Progress } from '~/components/ui/progress'
import { duration } from '~/lib/format'
import { useNow } from '~/lib/hooks/use-now'
import { cn } from '~/lib/utils'
import { STAGE_LABELS, STAGE_SUMMARIES, STAGES, type Character, type Run, type StageBadge, type StageId } from '../../contracts/types'
import { missedWords } from '../../domain/metrics'
import { BADGE_LABELS, currentStep, elapsed, lookOf, runProgress, shownRun, staleReason } from '../../domain/view'
import { fileUrl } from '../api'
import { STATE_TEXT, StatusDot } from '../status'

type RowProps = {
  character: Character
  stage: StageId
  index: number
  state: StageBadge
  selected: boolean
  onSelect: (stage: StageId) => void
  onRun: (stage: StageId) => void
  onStop: (runId: string) => void
}

/** How long the stage's shown run took, ticking while it works. */
function Took({ run }: { run: Run }) {
  const now = useNow(run.status === 'running')
  const ms = elapsed(run, now)
  return ms === null ? null : <span className="tabular-nums">{duration(ms)}</span>
}

/** What the working step is doing and how far it is. */
function Working({ run }: { run: Run }) {
  const step = currentStep(run)
  const fraction = runProgress(run)
  return <div className="mt-1 space-y-1">
    <p className="line-clamp-2 text-[10px] text-sky-700 dark:text-sky-300">{step ? `${step.label}${step.note ? ` · ${step.note}` : ''}` : 'Starting'}</p>
    <Progress fraction={fraction ?? 0} size="xs" label={`${STAGE_LABELS[run.stage]} progress`} />
  </div>
}

/** Why the newest run failed, once and in at most two lines: its error (an exception, a service down). A missed check is not a failure; it shows beside the state. */
function Failure({ run, labelled }: { run: Run; labelled: boolean }) {
  const text = run.error ?? 'It stopped with no error recorded.'
  return <p title={text} className="mt-0.5 line-clamp-2 text-[10px] leading-snug text-destructive">
    {labelled ? <span className="font-medium">Last run failed · </span> : null}{text}
  </p>
}

const StageRow = memo(function StageRow({ character, stage, index, state, selected, onSelect, onRun, onStop }: RowProps) {
  const run = shownRun(character, stage)
  const look = lookOf(run?.status === 'done' ? run : null)
  const working = character.stages[stage].runs.find((item) => item.status === 'running' || item.status === 'queued') ?? null
  const stale = run && state === 'stale' ? staleReason(character, run) : null
  const label = state === 'empty' ? 'Run' : 'Run again'
  const missed = run?.status === 'done' ? missedWords(run.gates) : null
  // the newest run's failure stays on the row even while an older run is picked
  const newest = character.stages[stage].runs.at(-1)
  const failed = newest?.status === 'failed' ? newest : null
  return <li className="relative">
    <div role="button" tabIndex={0} aria-current={selected ? 'step' : undefined} onClick={() => onSelect(stage)}
      onKeyDown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(stage) } }}
      className={cn('group relative flex cursor-pointer gap-2 rounded-md py-1.5 pr-1.5 pl-1 outline-none focus-visible:ring-2 focus-visible:ring-ring/50',
        selected ? 'bg-accent' : 'hover:bg-accent/50')}>
      <span className="relative z-10 grid size-5 shrink-0 place-items-center rounded-full border border-border bg-background text-[10px] font-medium tabular-nums text-muted-foreground">{index + 1}</span>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5">
          <span className="truncate text-small font-medium">{STAGE_LABELS[stage]}</span>
          <StatusDot state={state} />
        </div>
        <div className={cn('flex items-center gap-1.5 text-[10px]', STATE_TEXT[state])}>
          <span className="truncate">{stale ?? BADGE_LABELS[state]}</span>
          {missed ? <span className="truncate text-amber-700 dark:text-amber-400">· {missed}</span> : null}
          {run && run.startedAt !== null ? <span className="text-muted-foreground">· <Took run={run} /></span> : null}
        </div>
        {selected ? <p className="mt-0.5 text-[10px] leading-snug text-muted-foreground">{STAGE_SUMMARIES[stage]}</p> : null}
        {working?.status === 'running' ? <Working run={working} /> : null}
        {failed ? <Failure run={failed} labelled={state !== 'failed'} /> : null}
      </div>
      {look && run ? <img src={fileUrl({ characterId: character.id, stage, runId: run.id, path: look.path })} alt="" loading="lazy" draggable={false}
        className="size-10 shrink-0 rounded border border-border bg-muted/40 object-contain" /> : null}
      <div className="flex shrink-0 items-start">
        {working
          ? <button type="button" title={working.status === 'running' ? 'Stop this stage' : 'Take it out of the queue'} aria-label={`Stop ${STAGE_LABELS[stage]}`}
            onClick={(event) => { event.stopPropagation(); onStop(working.id) }}
            className="grid size-6 place-items-center rounded text-destructive hover:bg-destructive/10"><Square className="size-3" /></button>
          : <button type="button" title={`${label}: make a new ${STAGE_LABELS[stage].toLowerCase()} run with the settings for the next run`} aria-label={`${label} ${STAGE_LABELS[stage]}`}
            onClick={(event) => { event.stopPropagation(); onRun(stage) }}
            className={cn('grid size-6 place-items-center rounded text-muted-foreground hover:bg-background hover:text-primary', !selected && 'opacity-0 group-hover:opacity-100 group-focus-within:opacity-100')}>
            {state === 'empty' ? <Play className="size-3" /> : <RotateCcw className="size-3" />}
          </button>}
      </div>
    </div>
  </li>
})

/** The ten stages top to bottom, joined by a line: each with its state, time, look and Run / Run again / Stop. */
export const StageRail = memo(function StageRail({ character, states, selected, onSelect, onRun, onStop }: {
  character: Character; states: Record<StageId, StageBadge>; selected: StageId
  onSelect: (stage: StageId) => void; onRun: (stage: StageId) => void; onStop: (runId: string) => void
}) {
  return <nav aria-label="Stages" className="h-full min-h-0 overflow-y-auto p-1.5">
    <ol className="relative space-y-0.5">
      <span aria-hidden className="absolute top-4 bottom-4 left-[14px] w-px bg-border" />
      {STAGES.map((stage, index) => <StageRow key={stage} character={character} stage={stage} index={index} state={states[stage]} selected={stage === selected}
        onSelect={onSelect} onRun={onRun} onStop={onStop} />)}
    </ol>
  </nav>
})
