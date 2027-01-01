import { Copy, Eraser, GitFork, Save } from 'lucide-react'
import { ContextMenu } from '~/components/ui/context-menu'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { MergeCandidate, MergeExperiment, MergeResidency } from '~/plugins/model-studio/contracts/merge'
import { recipeSummary } from '~/plugins/model-studio/domain/merge/recipe'
import { StatusDot } from './theme'

const SHOWN = 6

/** What a chip's tooltip says: the recipe in a line, then where the candidate stands. */
function describe(experiment: MergeExperiment, candidate: MergeCandidate, inRam: boolean): string {
  const state = candidate.status === 'ready'
    ? candidate.saved ? 'saved to the library' : inRam ? 'in RAM' : 'dropped from RAM (merged again when used)'
    : candidate.status === 'failed' ? candidate.error ?? 'failed' : candidate.status
  return `${recipeSummary(candidate.recipe, experiment.sources)} · ${state}`
}

/**
 * The last candidates as chips in the bottom bar: a status dot, the name, its score once known and a mark while it is in RAM.
 * Click selects it (the candidate the test board and the agent treat as current), double-click loads its recipe into the
 * working recipe, right-click has the rest (fork, drop, save).
 */
export function CandidatesStrip({ experiment, residency, selected, onSelect, onLoad, onFork, onDrop, onSave, onMore }: {
  experiment: MergeExperiment
  residency: MergeResidency | null | undefined
  selected: string | null
  onSelect: (id: string) => void
  onLoad: (candidate: MergeCandidate) => void
  onFork: (candidate: MergeCandidate) => void
  onDrop: (candidate: MergeCandidate) => void
  onSave: (candidate: MergeCandidate) => void
  /** Opens the Candidates tab (all of them, the lineage). */
  onMore: () => void
}) {
  const kept = new Set((residency?.entries ?? []).filter((entry) => entry.experiment === experiment.id && entry.candidate).map((entry) => entry.candidate!))
  const recent = experiment.candidates.slice(-SHOWN)
  const hidden = experiment.candidates.length - recent.length
  if (!recent.length) return <span className="truncate text-small text-muted-foreground">No candidates yet. Merge makes the first.</span>
  return <ul aria-label="Recent candidates" className="flex min-w-0 items-center gap-1 overflow-hidden">
    {hidden > 0 ? <li className="shrink-0"><Tip label="Every candidate and their lineage"><button type="button" onClick={onMore} className="h-6 rounded-md px-1.5 text-[11px] text-muted-foreground tabular-nums outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">+{hidden}</button></Tip></li> : null}
    {recent.map((candidate) => {
      const inRam = kept.has(candidate.id)
      const active = candidate.status === 'queued' || candidate.status === 'merging'
      const fraction = candidate.status === 'merging' && candidate.progress && candidate.progress.max > 0 ? candidate.progress.value / candidate.progress.max : null
      return <li key={candidate.id} className="min-w-0 shrink">
        <ContextMenu items={[
          { label: 'Load this recipe', icon: Copy, onSelect: () => onLoad(candidate) },
          { label: 'Fork from this candidate', icon: GitFork, disabled: candidate.status !== 'ready', onSelect: () => onFork(candidate) },
          { label: 'Drop from RAM', icon: Eraser, disabled: !inRam, onSelect: () => onDrop(candidate) },
          { label: 'Save to the library…', icon: Save, disabled: candidate.status !== 'ready', onSelect: () => onSave(candidate) },
        ]}>
          <div>
            <Tip label={describe(experiment, candidate, inRam)} keys="click selects · double-click loads">
              <button type="button" data-merge={`candidate:${candidate.id}`} aria-pressed={selected === candidate.id} onClick={() => onSelect(candidate.id)} onDoubleClick={() => onLoad(candidate)}
                className={cn('relative flex h-6 max-w-32 items-center gap-1.5 overflow-hidden rounded-md border px-1.5 text-[11px] outline-none transition-colors duration-150 focus-visible:ring-2 focus-visible:ring-ring/50',
                  selected === candidate.id ? 'border-primary bg-primary/10 text-foreground' : 'border-transparent text-muted-foreground hover:bg-accent hover:text-foreground')}>
                <StatusDot status={candidate.status} />
                <span className="truncate">{candidate.name}</span>
                {typeof candidate.score === 'number' ? <span className="shrink-0 tabular-nums text-muted-foreground">{candidate.score.toFixed(1)}</span> : null}
                {inRam ? <span aria-label="in RAM" className="size-1 shrink-0 rounded-full bg-primary/70" /> : null}
                {active ? <span aria-hidden className="absolute inset-x-0 bottom-0 h-px bg-primary/20"><span className={cn('block h-full bg-primary', fraction === null && 'w-1/3 animate-pulse')} style={fraction === null ? undefined : { width: `${fraction * 100}%` }} /></span> : null}
              </button>
            </Tip>
          </div>
        </ContextMenu>
      </li>
    })}
  </ul>
}
