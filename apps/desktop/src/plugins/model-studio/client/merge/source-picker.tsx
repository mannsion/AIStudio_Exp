import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { Check, Search } from 'lucide-react'
import { type KeyboardEvent, useEffect, useMemo, useRef, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Badge, ToggleChip } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal } from '~/components/ui/modal'
import { useAction } from '~/lib/hooks/use-action'
import { errorMessage, plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { MergeExperiment } from '~/plugins/model-studio/contracts/merge'
import { mergeSourceOptions } from './api'
import { ModelPreview, sourceChips } from './ingredients'
import { formatBytes, Skeleton } from './theme'

export type SourceFeeds = 'model' | 'text_encoder' | 'vae' | 'lora'

const WHAT: Record<SourceFeeds, { title: string; noun: string; empty: string }> = {
  model: { title: 'Add a model', noun: 'model', empty: 'Weightroom has no model of this architecture yet. Download one in the Model Library.' },
  text_encoder: { title: 'Add a text encoder', noun: 'text encoder', empty: 'Weightroom has no text encoder for this architecture yet.' },
  vae: { title: 'Add a VAE', noun: 'VAE', empty: 'Weightroom has no VAE for this architecture yet.' },
  lora: { title: 'Add a LoRA', noun: 'LoRA', empty: 'Weightroom has no LoRA for this architecture yet.' },
}

/**
 * Picks a file from Weightroom for the experiment: the models that fit its architecture (the first model also decides the
 * architecture), each with its picture, what it is, how big and why one does not fit; the ones that fit come first. Filter by
 * name, family and precision; ↑/↓ move, Enter adds. A LoRA picker stays open to add several.
 */
export function SourcePicker({ open, onOpenChange, experiment, feeds, onPick, replacing = null }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  experiment: MergeExperiment
  feeds: SourceFeeds
  /** Adds the file (Weightroom record id) to the experiment. */
  onPick: (record: string, feeds: SourceFeeds) => Promise<unknown>
  /** the source whose model the pick replaces (it keeps its letter and every place it is wired), or null to add one */
  replacing?: MergeExperiment['sources'][number] | null
}) {
  const [text, setText] = useState('')
  const [search, setSearch] = useState('')
  const [family, setFamily] = useState<string | null>(null)
  const [precision, setPrecision] = useState<string | null>(null)
  const [cursor, setCursor] = useState(0)
  const { run, busy, error } = useAction()
  const [adding, setAdding] = useState<string | null>(null)
  const listRef = useRef<HTMLUListElement>(null)
  useEffect(() => {
    const timer = setTimeout(() => setSearch(text.trim()), 250)
    return () => clearTimeout(timer)
  }, [text])
  useEffect(() => { if (!open) { setText(''); setFamily(null); setPrecision(null); setCursor(0) } }, [open])
  const what = WHAT[feeds]
  const options = useQuery({
    queryKey: ['merge-source-options', experiment.id, feeds, search],
    queryFn: () => mergeSourceOptions({ data: { id: experiment.id, feeds, ...(search ? { query: search } : {}) } }),
    enabled: open, placeholderData: keepPreviousData,
  })
  const all = options.data?.options
  const have = new Set(experiment.sources.map((source) => source.record))
  const families = useMemo(() => [...new Set((all ?? []).map((option) => option.family).filter((value): value is string => Boolean(value)))].sort(), [all])
  const precisions = useMemo(() => [...new Set((all ?? []).map((option) => option.quantized ?? option.precision).filter((value): value is string => Boolean(value)))].sort(), [all])
  const list = useMemo(() => (all ?? [])
    .filter((option) => (!family || option.family === family) && (!precision || (option.quantized ?? option.precision) === precision))
    .sort((a, b) => Number(b.compatible) - Number(a.compatible) || a.name.localeCompare(b.name)), [all, family, precision])
  const active = Math.min(cursor, Math.max(0, list.length - 1))

  useEffect(() => { listRef.current?.children[active]?.scrollIntoView({ block: 'nearest' }) }, [active])

  function pick(record: string) {
    setAdding(record)
    void run(async () => {
      await onPick(record, feeds)
      if (feeds !== 'lora' || replacing) onOpenChange(false)
    }).finally(() => setAdding(null))
  }
  function keys(event: KeyboardEvent) {
    if (event.key === 'ArrowDown') { event.preventDefault(); setCursor(Math.min(list.length - 1, active + 1)) }
    else if (event.key === 'ArrowUp') { event.preventDefault(); setCursor(Math.max(0, active - 1)) }
    else if (event.key === 'Enter') {
      const option = list[active]
      if (option && option.compatible && !have.has(option.record) && !busy) { event.preventDefault(); pick(option.record) }
    }
  }

  return <Modal open={open} onOpenChange={onOpenChange} title={replacing ? `Replace ${replacing.id} · ${replacing.name}` : what.title} width="lg" height="min(40rem, 84vh)"
    description={replacing ? `The model you pick takes ${replacing.id}'s place: every merge step that uses ${replacing.id} keeps it, and its pictures are drawn again.` : experiment.architecture ? `${what.noun === 'model' ? 'Models' : `${what.noun[0]!.toUpperCase()}${what.noun.slice(1)}s`} from the Model Library that fit this experiment.` : 'The first model decides the experiment’s architecture.'}>
    <div className="flex h-full min-h-0 flex-col gap-2.5" onKeyDown={keys}>
      <div className="relative shrink-0">
        <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
        <Input autoFocus value={text} onChange={(event) => { setText(event.target.value); setCursor(0) }} placeholder={`Search ${what.noun}s by name…`} aria-label={`Search ${what.noun}s`} data-merge-search className="h-8 pl-8" />
      </div>
      {families.length > 1 || precisions.length > 1
        ? <div className="flex shrink-0 flex-wrap items-center gap-1.5">
          {families.length > 1 ? families.map((value) => <ToggleChip key={value} active={family === value} onClick={() => { setFamily(family === value ? null : value); setCursor(0) }}>{value}</ToggleChip>) : null}
          {families.length > 1 && precisions.length > 1 ? <span aria-hidden className="mx-0.5 h-3 w-px bg-border" /> : null}
          {precisions.length > 1 ? precisions.map((value) => <ToggleChip key={value} active={precision === value} onClick={() => { setPrecision(precision === value ? null : value); setCursor(0) }}>{value}</ToggleChip>) : null}
        </div>
        : null}
      {error ? <ErrorLine variant="inline" message={error} /> : null}
      <div className="min-h-0 flex-1 overflow-y-auto">
        {options.isPending ? <ul className="space-y-2" aria-busy>{[0, 1, 2, 3].map((index) => <li key={index} className="flex gap-3 rounded-lg border border-border p-2.5"><Skeleton className="size-14 shrink-0 rounded-lg" /><div className="flex-1 space-y-2"><Skeleton className="h-3.5 w-2/5" /><Skeleton className="h-3 w-3/5" /></div></li>)}</ul>
          : options.error ? <ErrorLine variant="inline" message={errorMessage(options.error)} onRetry={() => void options.refetch()} />
            : list.length
              ? <ul ref={listRef} className="space-y-2">
                {list.map((option, index) => {
                  const added = have.has(option.record)
                  const blocked = !option.compatible
                  return <li key={option.record} onMouseMove={() => { if (cursor !== index) setCursor(index) }}
                    className={cn('flex items-start gap-3 rounded-lg border bg-background/60 p-2.5 transition-colors duration-150', index === active ? 'border-primary/60 bg-primary/5' : 'border-border', blocked && 'opacity-70')}>
                    <div className="size-14 shrink-0 overflow-hidden rounded-lg bg-muted ring-1 ring-border/60">
                      <ModelPreview source={{ id: option.id, record: option.record }} className="size-full" />
                    </div>
                    <div className="min-w-0 flex-1 space-y-1">
                      <p className="truncate text-small font-medium" title={option.name}>{option.name}{option.version ? <span className="font-normal text-muted-foreground"> · {option.version}</span> : null}</p>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {option.family ? <Badge shape="pill">{option.family}</Badge> : null}
                        {sourceChips(option)}
                        <span className="text-[10px] text-muted-foreground tabular-nums">{formatBytes(option.size)}</span>
                      </div>
                      {option.triggerWords.length ? <p className="truncate font-mono text-[10px] text-muted-foreground">{option.triggerWords.slice(0, 4).join(', ')}{option.triggerWords.length > 4 ? ` +${option.triggerWords.length - 4}` : ''}</p> : null}
                      {blocked && option.problem ? <p className="text-[11px] text-destructive">{option.problem}</p> : null}
                    </div>
                    {added ? <span className="flex shrink-0 items-center gap-1 pt-1 text-small text-primary"><Check className="size-3.5" />Added</span>
                      : <Button size="sm" variant={blocked ? 'outline' : index === active ? 'default' : 'outline'} disabled={blocked || busy} onClick={() => pick(option.record)}>{adding === option.record ? (replacing ? 'Replacing…' : 'Adding…') : (replacing ? `Use as ${replacing.id}` : 'Add')}</Button>}
                  </li>
                })}
              </ul>
              : <EmptyState variant="inline" title={search || family || precision ? `No ${what.noun} matches.` : what.empty} />}
      </div>
      <p className="shrink-0 text-[10px] text-muted-foreground">{plural(list.length, what.noun)} shown · ↑ ↓ choose · Enter adds{options.isFetching && !options.isPending ? ' · updating…' : ''}</p>
    </div>
  </Modal>
}
