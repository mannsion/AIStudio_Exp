import * as Popover from '@radix-ui/react-popover'
import { CircleAlert, Grid3x3, LoaderCircle, Merge, SlidersHorizontal, Sparkles, Layers, Target, type LucideIcon } from 'lucide-react'
import { type ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { MergeCandidate, MergeComponent, MergeExperiment, MergeRecipe, MergeResidency } from '~/plugins/model-studio/contracts/merge'
import { CandidatesStrip } from './candidates-rail'
import { ComponentsCard, componentsSummary } from './components-card'
import { estimateRam, lastMergeSeconds, type MergeView } from './hooks'
import { LoraCard, lorasSummary } from './lora-card'
import { OutputCard, outputSummary } from './output-card'
import { formatKeys } from './shortcuts'
import type { SourceFeeds } from './source-picker'
import { formatBytes } from './theme'

const CHIP = 'inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md border border-border bg-background px-2 text-small tabular-nums outline-none transition-colors duration-150 hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 data-[state=open]:border-primary/60 data-[state=open]:bg-primary/5'

/** A chip that opens a popover above the bar. */
function ChipPopover({ icon: Icon, label, id, width = 'min(30rem,calc(100vw-2rem))', children }: { icon: LucideIcon; label: string; id: string; width?: string; children: ReactNode }) {
  return <Popover.Root>
    <Popover.Trigger asChild>
      <button type="button" data-merge={id} className={CHIP}><Icon className="size-3.5 shrink-0 text-muted-foreground" /><span className="max-w-44 truncate">{label}</span></button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="top" align="start" sideOffset={8} collisionPadding={12} data-merge-popover style={{ width }}
        className="z-50 max-h-[min(36rem,72vh)] overflow-y-auto rounded-lg border border-border bg-popover p-3 text-popover-foreground shadow-lg outline-none">
        {children}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

/**
 * The bar under every tab: chips for the parts that are not on the graph (text encoder and VAE, LoRAs, output; each opens its
 * own popover), the RAM and time estimate, what blocks a merge, the last candidates and the actions: XY…, Optimize… and
 * Merge, which shows the progress of the merge in flight.
 */
export function BottomBar({ experiment, recipe, views, problems, merging, progress, residency, selectedCandidate, readOnly, onChange, onAddSource, onRemoveSource, onMerge, onPlot, onOptimize, onSelectCandidate, onLoadCandidate, onForkCandidate, onDropCandidate, onSaveCandidate, onMoreCandidates }: {
  experiment: MergeExperiment
  recipe: MergeRecipe | null
  views: Partial<Record<MergeComponent, MergeView>>
  problems: string[]
  /** A merge was asked for and has not come back yet, or one is queued or running. */
  merging: boolean
  /** The merge in flight: a label and its fraction when known. */
  progress: { label: string; fraction: number | null } | null
  residency: MergeResidency | null | undefined
  selectedCandidate: string | null
  readOnly: boolean
  onChange: (update: (recipe: MergeRecipe) => MergeRecipe, label?: string) => void
  onAddSource: (feeds: SourceFeeds) => void
  onRemoveSource: (source: string) => void
  onMerge: () => void
  onPlot: () => void
  onOptimize: () => void
  onSelectCandidate: (id: string) => void
  onLoadCandidate: (candidate: MergeCandidate) => void
  onForkCandidate: (candidate: MergeCandidate) => void
  onDropCandidate: (candidate: MergeCandidate) => void
  onSaveCandidate: (candidate: MergeCandidate) => void
  onMoreCandidates: () => void
}) {
  const lora = experiment.mergeKind === 'lora'
  const estimate = recipe ? estimateRam(experiment, recipe) : null
  const seconds = lastMergeSeconds(experiment.candidates)
  const over = estimate !== null && residency?.available && estimate > residency.budget
  const blocked = problems.length > 0
  const sweepable = !lora && Boolean(recipe) && !blocked

  return <footer data-merge="bottom-bar" className="relative z-10 shrink-0 border-t border-border bg-card">
    {merging && progress
      ? <span aria-hidden className="absolute inset-x-0 top-0 h-0.5 overflow-hidden bg-primary/15">
        <span className={cn('block h-full bg-primary transition-[width] duration-500', progress.fraction === null && 'w-1/3 animate-pulse')} style={progress.fraction === null ? undefined : { width: `${Math.round(progress.fraction * 100)}%` }} />
      </span>
      : null}
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 px-3 py-2">
      <div className="flex shrink-0 items-center gap-1.5">
        {lora ? null
          : <ChipPopover icon={Layers} id="components" label={componentsSummary(recipe)}>
            <ComponentsCard experiment={experiment} recipe={recipe} views={views} onChange={onChange} onAdd={onAddSource} onRemove={onRemoveSource} />
          </ChipPopover>}
        <ChipPopover icon={Sparkles} id="loras" label={lorasSummary(experiment, recipe)}>
          <LoraCard experiment={experiment} recipe={recipe} onChange={onChange} onAdd={() => onAddSource('lora')} onRemove={onRemoveSource} />
        </ChipPopover>
        <ChipPopover icon={SlidersHorizontal} id="output" label={outputSummary(recipe)} width="min(26rem,calc(100vw-2rem))">
          <OutputCard recipe={recipe} architecture={experiment.architecture} onChange={onChange} />
        </ChipPopover>
      </div>

      <p className="shrink-0 text-small text-muted-foreground tabular-nums" aria-live="polite">
        {estimate ? <>est. <span className={cn(over && 'text-amber-600 dark:text-amber-400')} title={over ? 'More than the RAM budget: the candidate will not be kept' : undefined}>{formatBytes(estimate)}</span></> : lora ? 'LoRA merges are small and quick' : 'add a model to estimate'}
        {seconds ? ` · ~${Math.round(seconds)} s` : ''}
      </p>

      {blocked
        ? <Popover.Root>
          <Popover.Trigger asChild>
            <button type="button" className={cn(CHIP, 'border-amber-500/40 text-amber-700 hover:bg-amber-500/10 dark:text-amber-300')}><CircleAlert className="size-3.5" />{problems.length === 1 ? '1 problem' : `${problems.length} problems`}</button>
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Content side="top" align="start" sideOffset={8} data-merge-popover className="z-50 w-[min(26rem,calc(100vw-2rem))] rounded-lg border border-border bg-popover p-3 text-popover-foreground shadow-lg outline-none">
              <h3 className="font-serif text-ui font-semibold">Fix before merging</h3>
              <ul className="mt-1.5 list-disc space-y-1 pl-4 text-small text-amber-700 dark:text-amber-300">{problems.map((problem) => <li key={problem}>{problem}</li>)}</ul>
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
        : null}

      <div className="min-w-24 flex-1"><CandidatesStrip experiment={experiment} residency={residency} selected={selectedCandidate} onSelect={onSelectCandidate} onLoad={onLoadCandidate} onFork={onForkCandidate} onDrop={onDropCandidate} onSave={onSaveCandidate} onMore={onMoreCandidates} /></div>

      <div className="ml-auto flex shrink-0 items-center gap-1.5">
        <Tip label={lora ? 'Sweeps apply to model merges' : blocked ? 'Fix the problems first' : 'Sweep one or two settings across a grid of candidates'}>
          <span><Button variant="outline" size="sm" data-merge="plot" aria-label="XY plot" disabled={!sweepable || readOnly} onClick={onPlot}><Grid3x3 className="size-3.5" />XY plot…</Button></span>
        </Tip>
        <Tip label={lora ? 'The optimizer works on model merges' : blocked ? 'Fix the problems first' : 'Let a picture judge search for the best settings'}>
          <span><Button variant="outline" size="sm" data-merge="optimize" aria-label="Optimize" disabled={!sweepable || readOnly} onClick={onOptimize}><Target className="size-3.5" />Optimize…</Button></span>
        </Tip>
        <Tip label={blocked ? problems[0]! : merging ? 'A merge is already running' : 'Merge the working recipe into a candidate'} keys={formatKeys('Mod+Enter')}>
          <span>
            <Button data-merge="merge-button" disabled={blocked || merging || readOnly} onClick={onMerge} className="min-w-28">
              {merging ? <LoaderCircle className="size-4 animate-spin" /> : <Merge className="size-4" />}
              {merging ? progress?.label ?? 'Merging' : 'Merge'}
              {merging ? null : <kbd className="ml-0.5 hidden rounded bg-primary-foreground/20 px-1 font-sans text-[10px] @[60rem]/merge:inline">{formatKeys('Mod+Enter')}</kbd>}
            </Button>
          </span>
        </Tip>
      </div>
    </div>
  </footer>
}
