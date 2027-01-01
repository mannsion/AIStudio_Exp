import { ChevronDown, FileText, Maximize2, Minimize2, Plus, Replace, Trash2, type LucideIcon } from 'lucide-react'
import { type KeyboardEvent, type ReactNode, useId, useState } from 'react'
import { ActionMenu } from '~/components/ui/action-menu'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { NumberBox } from '~/components/ui/number-input'
import { Tip } from '~/components/ui/tooltip'
import { plural } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { MergeExperiment, MergeSource } from '~/plugins/model-studio/contracts/merge'
import { mergeModelPreviewUrl } from './api'
import { useCardOpen, useIngredientsCompact, type MergeCardId } from './state'
import { formatBytes, SourceBadge, SourceTile } from './theme'

export { SourceBadge, sourceColor } from './theme'

/*
 * The recipe column's shared pieces live here with the ingredients strip: the collapsible card frame and the slider field the
 * cards use, the chips that say what a file is, and the strip of preview cards, one per model being merged.
 */

/** A card of the recipe column: a title with a one-line summary, folding open and shut (remembered). */
export function RecipeCard({ card, icon: Icon, title, summary, children }: { card: MergeCardId; icon: LucideIcon; title: string; summary?: ReactNode; children: ReactNode }) {
  const [open, setOpen] = useCardOpen(card)
  return <section className="rounded-xl border border-border bg-card/40">
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}
      className="flex w-full items-center gap-2 rounded-xl px-3 py-2.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring/50">
      <Icon className="size-4 shrink-0 text-primary" />
      <h2 className="shrink-0 font-serif text-ui font-semibold">{title}</h2>
      <span className="min-w-0 flex-1 truncate text-right text-small text-muted-foreground">{summary}</span>
      <ChevronDown className={cn('size-4 shrink-0 text-muted-foreground transition-transform', !open && '-rotate-90')} />
    </button>
    {open ? <div className="space-y-3 border-t border-border px-3 py-3">{children}</div> : null}
  </section>
}

/** A labelled slider with its number box: the value changes while dragging, a typed value on Enter or blur. */
export function SliderField({ label, hint, value, min, max, step, onChange }: {
  label: string; hint?: string; value: number; min: number; max: number; step: number; onChange: (value: number) => void
}) {
  const id = useId()
  return <div className="space-y-1">
    <div className="flex items-center justify-between gap-2">
      <label htmlFor={id} className="min-w-0 truncate text-small font-medium">{label}</label>
      <NumberBox value={value} min={min} max={max} step={step} ariaLabel={label} className="w-20" onCommit={onChange} />
    </div>
    <input id={id} type="range" min={min} max={max} step={step} value={Math.min(max, Math.max(min, value))} onChange={(event) => onChange(Number(event.target.value))} className="block h-4 w-full accent-primary" />
    {hint ? <p className="text-[10px] text-muted-foreground">{hint}</p> : null}
  </div>
}

/** What a file is, in chips: its precision, a quantized layout it is converted from, a merge it already is. */
export const sourceChips = (source: MergeSource) => <>
  {source.precision ? <Badge title="The file's precision">{source.precision}</Badge> : null}
  {source.quantized ? <Badge tone="warn" title={`This file is quantized (${source.quantized}). It is converted to full precision while merging, layer by layer.`}>dequantized · {source.quantized}</Badge> : null}
  {source.mergedFrom ? <Badge tone="accent" title={`Already a merge in the library, made from ${source.mergedFrom.join(', ')}`}>merge of {source.mergedFrom.length}</Badge> : null}
</>

/** The preview picture of a library model, or its letter tile when Weightroom has none. */
export function ModelPreview({ source, className }: { source: Pick<MergeSource, 'id' | 'record'>; className?: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) return <SourceTile id={source.id} className={cn('text-xl', className)} />
  return <img src={mergeModelPreviewUrl(source.record)} alt="" loading="lazy" decoding="async" onError={() => setFailed(true)} className={cn('object-cover', className)} />
}

const TRIGGER_SHOWN = 2

function IngredientCard({ source, mergeInfo, wired, onOpen, onRemove, onReplace, readOnly }: {
  source: MergeSource
  mergeInfo: string | null | undefined
  /** false when the recipe's graph does not read this source */
  wired: boolean
  onOpen: () => void
  onRemove: () => void
  onReplace: () => void
  readOnly: boolean
}) {
  const open = (event: KeyboardEvent) => { if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) { event.preventDefault(); onOpen() } }
  const words = source.triggerWords.slice(0, TRIGGER_SHOWN)
  return <li data-merge={`source:${source.id}`} className="group relative w-[16rem] shrink-0 snap-start">
    <div role="button" tabIndex={0} onClick={onOpen} onKeyDown={open} aria-label={`${source.name}: open its model card`}
      className={cn('flex h-full cursor-pointer gap-2.5 rounded-xl border border-border bg-card p-2 outline-none transition-[border-color,box-shadow,opacity] duration-150',
        'hover:border-primary/50 hover:shadow-sm focus-visible:ring-2 focus-visible:ring-ring/50', !wired && 'opacity-70 hover:opacity-100')}>
      <div className="relative size-16 shrink-0 overflow-hidden rounded-lg bg-muted ring-1 ring-border/60">
        <ModelPreview source={source} className="size-full" />
        <SourceBadge id={source.id} size="sm" className="absolute top-1 left-1 shadow-sm" />
      </div>
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <p className="truncate pr-5 text-small font-medium leading-tight" title={source.name}>{source.name}{source.version ? <span className="font-normal text-muted-foreground"> · {source.version}</span> : null}</p>
        <p className="truncate text-[10px] text-muted-foreground tabular-nums">{source.family ?? 'unknown family'}{source.precision ? ` · ${source.precision}` : ''} · {formatBytes(source.size)}</p>
        <div className="flex flex-wrap items-center gap-1">
          {source.quantized ? <Badge tone="warn" title={`Quantized (${source.quantized}); converted to full precision while merging, layer by layer.`}>dequantized · {source.quantized}</Badge> : null}
          {source.mergedFrom ? <Badge tone="accent" title={`Already a merge in the library, made from ${source.mergedFrom.join(', ')}`}>merge of {source.mergedFrom.length}</Badge>
            : mergeInfo ? <Badge tone="accent" title={mergeInfo}>merge · see card</Badge> : null}
          {wired ? null : <Badge title="No operation in the graph reads this model yet. Drag from its port on the canvas.">not wired</Badge>}
        </div>
        {words.length ? <p className="truncate font-mono text-[10px] text-muted-foreground" title={source.triggerWords.join(', ')}>{words.join(', ')}{source.triggerWords.length > TRIGGER_SHOWN ? ` +${source.triggerWords.length - TRIGGER_SHOWN}` : ''}</p> : null}
      </div>
    </div>
    <div className="absolute top-1 right-1 flex items-center gap-0.5 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100 has-[[data-state=open]]:opacity-100">
      <Tip label={`Replace ${source.id} with another model: it keeps its place in every merge step`}>
        <button type="button" disabled={readOnly} onClick={onReplace} aria-label={`Replace ${source.id} (${source.name})`}
          className="flex h-6 items-center gap-1 rounded bg-card/90 px-1.5 text-[11px] font-medium text-muted-foreground shadow-sm outline-none backdrop-blur-sm hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 disabled:opacity-50"><Replace className="size-3" />Replace</button>
      </Tip>
      <ActionMenu label={`${source.name} menu`} className="size-6 bg-card/90 shadow-sm backdrop-blur-sm" items={[
        { label: 'Open model card', icon: FileText, onSelect: onOpen },
        { label: `Replace ${source.id} with another model…`, icon: Replace, disabled: readOnly, onSelect: onReplace },
        null,
        { label: 'Remove from the experiment', icon: Trash2, destructive: true, disabled: readOnly, onSelect: onRemove },
      ]} />
    </div>
  </li>
}

function IngredientPill({ source, wired, onOpen }: { source: MergeSource; wired: boolean; onOpen: () => void }) {
  return <li data-merge={`source:${source.id}`} className="shrink-0">
    <button type="button" onClick={onOpen} title={`${source.name}${source.version ? ` · ${source.version}` : ''}`}
      className={cn('flex h-7 max-w-52 items-center gap-1.5 rounded-full border border-border bg-card py-0.5 pr-2.5 pl-0.5 text-small outline-none transition-colors hover:border-primary/50 focus-visible:ring-2 focus-visible:ring-ring/50', !wired && 'opacity-70')}>
      <SourceBadge id={source.id} size="sm" className="rounded-full" /><span className="truncate">{source.name}</span>
    </button>
  </li>
}

/**
 * Ingredients: a strip of preview cards, one per model being merged (a LoRA experiment shows its LoRAs). Each card has the
 * model's picture, its letter, name and version, family, precision and size, what the file is (dequantized, already a merge)
 * and its first trigger words; click opens its model card, the menu removes it. The strip folds into slim pills.
 */
export function IngredientsStrip({ experiment, wiredIds, mergeInfo, onAdd, onRemove, onReplace, onOpenCard, readOnly = false }: {
  experiment: MergeExperiment
  /** The sources the recipe's graph reads; null when the recipe is not a graph (then none is marked unwired). */
  wiredIds: ReadonlySet<string> | null
  mergeInfo: Record<string, string | null> | undefined
  onAdd: () => void
  onRemove: (source: string) => void
  /** Puts another model behind the source's letter. */
  onReplace: (source: MergeSource) => void
  onOpenCard: (source: MergeSource) => void
  readOnly?: boolean
}) {
  const policies = usePolicies()
  const [compact, setCompact] = useIngredientsCompact()
  const lora = experiment.mergeKind === 'lora'
  const sources = experiment.sources.filter((source) => lora ? source.feeds === 'lora' : source.feeds === 'model')
  const full = experiment.sources.length >= policies.studio.merge.sourcesMax
  const noun = lora ? 'LoRA' : 'model'
  const wired = (id: string) => lora || !wiredIds || wiredIds.has(id)

  return <section aria-label="Ingredients" data-merge="ingredients" className="shrink-0 border-b border-border bg-card/30">
    <div className="flex h-9 items-center gap-2 px-3">
      <h2 className="font-serif text-ui font-semibold">Ingredients</h2>
      <span className="min-w-0 flex-1 truncate text-small text-muted-foreground">
        {sources.length ? `${plural(sources.length, noun)}${full ? ' · the experiment is full' : ''}` : `Add the ${noun}s you want to merge`}
      </span>
      {sources.length > 1 ? <Tip label={compact ? 'Show full cards' : 'Fold into pills'}><Button variant="ghost" size="icon-sm" aria-label={compact ? 'Show full cards' : 'Fold into pills'} aria-pressed={compact} onClick={() => setCompact(!compact)}>
        {compact ? <Maximize2 className="size-3.5" /> : <Minimize2 className="size-3.5" />}</Button></Tip> : null}
      <Tip label={full ? 'The experiment holds as many files as it can' : `Add a ${noun} from the library`} keys="A">
        <Button variant="outline" size="sm" data-merge="add-source" disabled={full || readOnly} onClick={onAdd}><Plus className="size-3.5" />Add {noun}</Button>
      </Tip>
    </div>
    {sources.length
      ? <ul className={cn('flex snap-x items-stretch gap-2 overflow-x-auto px-3 pb-2.5', compact && 'pb-2')}>
        {sources.map((source) => compact
          ? <IngredientPill key={source.id} source={source} wired={wired(source.id)} onOpen={() => onOpenCard(source)} />
          : <IngredientCard key={source.id} source={source} mergeInfo={mergeInfo?.[source.id]} wired={wired(source.id)} readOnly={readOnly} onOpen={() => onOpenCard(source)} onRemove={() => onRemove(source.id)} onReplace={() => onReplace(source)} />)}
        {!compact && !full
          ? <li className="shrink-0 snap-start">
            <button type="button" onClick={onAdd} disabled={readOnly}
              className="flex h-full min-h-20 w-40 flex-col items-center justify-center gap-1 rounded-xl border border-dashed border-border text-small text-muted-foreground outline-none transition-colors hover:border-primary/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 disabled:opacity-50">
              <Plus className="size-4" />Add {noun}
            </button>
          </li>
          : null}
      </ul>
      : <div className="px-3 pb-3">
        <div className="flex items-center gap-4 rounded-xl border border-dashed border-border p-4">
          <div className="min-w-0 flex-1">
            <p className="text-ui font-medium">{lora ? 'No LoRAs yet' : 'No models yet'}</p>
            <p className="text-small text-muted-foreground">
              {lora ? 'Add the LoRAs to merge into one. The result is a new LoRA at the rank you choose.' : 'Weightroom lists the models that fit. The first one you add decides the architecture and its blocks; every next one must fit it.'}
            </p>
          </div>
          <Button onClick={onAdd} disabled={readOnly}><Plus className="size-4" />Add {noun}</Button>
        </div>
      </div>}
  </section>
}
