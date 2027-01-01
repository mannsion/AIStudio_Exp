import { Check, RotateCcw, Search } from 'lucide-react'
import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { Badge } from '~/components/ui/badge'
import { Input } from '~/components/ui/input'
import { NumberBox } from '~/components/ui/number-input'
import { Switch } from '~/components/ui/switch'
import { Tabs } from '~/components/ui/tabs'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { MergeMethodId } from '~/plugins/model-studio/contracts/merge'
import { MERGE_METHODS, MERGE_METHOD_GROUPS, type MergeMethodGroup, type MergeMethodSpec } from '~/plugins/model-studio/domain/merge/methods'
import { OpGlyph } from './theme'

type Params = Record<string, number | boolean>
type Spec = MergeMethodSpec<string>

/** A slider on a filled track: the track shows how far the value is, the thumb is the grip. Fires on every move. */
export function Slider({ value, min, max, step, onChange, ariaLabel, disabled, className }: {
  value: number; min: number; max: number; step: number; onChange: (value: number) => void; ariaLabel: string; disabled?: boolean; className?: string
}) {
  const clamped = Math.min(max, Math.max(min, value))
  const percent = max > min ? ((clamped - min) / (max - min)) * 100 : 0
  return <input type="range" aria-label={ariaLabel} min={min} max={max} step={step} value={clamped} disabled={disabled}
    onChange={(event) => onChange(Number(event.target.value))}
    style={{ background: `linear-gradient(to right, var(--primary) ${percent}%, var(--muted) ${percent}%)` }}
    className={cn('block h-1.5 w-full cursor-pointer appearance-none rounded-full outline-none transition-opacity focus-visible:ring-2 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-50',
      '[&::-webkit-slider-thumb]:size-3.5 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-primary [&::-webkit-slider-thumb]:bg-background [&::-webkit-slider-thumb]:shadow-sm [&::-webkit-slider-thumb]:transition-transform hover:[&::-webkit-slider-thumb]:scale-110',
      '[&::-moz-range-thumb]:size-3.5 [&::-moz-range-thumb]:rounded-full [&::-moz-range-thumb]:border-2 [&::-moz-range-thumb]:border-primary [&::-moz-range-thumb]:bg-background', className)} />
}

/** A method's parameters: a slider with its number box for a real range, a number box for a tiny one, a switch for a flag. Each resets to its default. */
export function ParamsEditor({ spec, params, onChange }: { spec: Spec; params: Params; onChange: (params: Params) => void }) {
  if (!spec.params.length) return null
  return <div className="space-y-3 rounded-lg border border-border bg-background/50 p-2.5">
    {spec.params.map((param) => {
      const value = params[param.name] ?? param.default
      const set = (next: number | boolean) => onChange({ ...params, [param.name]: next })
      const changed = value !== param.default
      const reset = changed
        ? <Tip label="Back to the default"><button type="button" aria-label={`Reset ${param.label}`} onClick={() => set(param.default)}
          className="grid size-5 place-items-center rounded text-muted-foreground outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50"><RotateCcw className="size-3" /></button></Tip>
        : <span className="size-5" />
      const head = <span className="min-w-0 flex-1"><span className="block truncate text-small font-medium">{param.label}</span><span className="block text-[10px] leading-snug text-muted-foreground">{param.hint}</span></span>
      if (param.kind === 'boolean') {
        return <label key={param.name} data-merge={`param:${param.name}`} className="flex items-start gap-2">
          {head}{reset}<Switch checked={value === true} onCheckedChange={set} aria-label={param.label} />
        </label>
      }
      const min = param.min ?? 0
      const max = param.max ?? Math.max(1, Number(param.default) * 2)
      const number = typeof value === 'number' ? value : Number(param.default)
      const step = param.step ?? (max - min > 20 ? 1 : 0.01)
      if (max - min < 0.5) {
        return <div key={param.name} data-merge={`param:${param.name}`} className="flex items-start gap-2">
          {head}{reset}<NumberBox value={number} min={min} max={max} step={param.step ?? (max - min) / 100} ariaLabel={param.label} className="w-24 tabular-nums" onCommit={set} />
        </div>
      }
      return <div key={param.name} data-merge={`param:${param.name}`} className="space-y-1.5">
        <div className="flex items-start gap-2">{head}{reset}<NumberBox value={number} min={min} max={max} step={step} ariaLabel={param.label} className="w-20 tabular-nums" onCommit={set} /></div>
        <Slider value={number} min={min} max={max} step={step} ariaLabel={param.label} onChange={set} />
      </div>
    })}
  </div>
}

const arity = (spec: Spec) => spec.inputs.min === spec.inputs.max ? `${spec.inputs.min} inputs` : `${spec.inputs.min}–${spec.inputs.max} inputs`

/**
 * The methods to choose from: group tabs, a search over names and descriptions, and one rich row per method (what it does,
 * what α means for it, how many inputs it takes). The current one is marked. Keyboard: type to search, ↑/↓ move, Enter picks.
 * `methods` defaults to the model merge methods; pass `LORA_MERGE_METHODS` for a LoRA experiment.
 */
export function MethodPicker({ value, onSelect, methods = MERGE_METHODS as Record<string, Spec>, autoFocus = false, className }: {
  value: string | null
  onSelect: (id: MergeMethodId) => void
  methods?: Record<string, Spec>
  autoFocus?: boolean
  className?: string
}) {
  const all = useMemo(() => Object.values(methods), [methods])
  const groups = useMemo(() => MERGE_METHOD_GROUPS.filter((group) => all.some((spec) => spec.group === group.id)), [all])
  const [picked, setPicked] = useState<MergeMethodGroup | null>(null)
  const [query, setQuery] = useState('')
  const [cursor, setCursor] = useState(0)
  const listId = useId()
  const list = useRef<HTMLDivElement>(null)
  const group = picked ?? (value ? methods[value]?.group : undefined) ?? groups[0]?.id ?? 'blend'

  const shown = useMemo(() => {
    const text = query.trim().toLowerCase()
    if (!text) return all.filter((spec) => spec.group === group)
    const order = new Map(MERGE_METHOD_GROUPS.map((item, at) => [item.id, at]))
    return all
      .filter((spec) => [spec.label, spec.id, spec.description, spec.alphaLabel].some((part) => part.toLowerCase().includes(text)))
      .sort((a, b) => (order.get(a.group) ?? 0) - (order.get(b.group) ?? 0))
  }, [all, group, query])

  useEffect(() => {
    const at = shown.findIndex((spec) => spec.id === value)
    setCursor(Math.max(0, at))
  }, [shown, value])
  useEffect(() => { list.current?.querySelector<HTMLElement>('[data-active="true"]')?.scrollIntoView({ block: 'nearest' }) }, [cursor, shown])

  const choose = (spec: Spec | undefined) => { if (spec) onSelect(spec.id as MergeMethodId) }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowDown') { event.preventDefault(); setCursor((at) => Math.min(shown.length - 1, at + 1)) }
    else if (event.key === 'ArrowUp') { event.preventDefault(); setCursor((at) => Math.max(0, at - 1)) }
    else if (event.key === 'Enter' && (event.target as HTMLElement).tagName === 'INPUT') { event.preventDefault(); choose(shown[cursor]) }
    else if (event.key === 'Escape' && query) { event.preventDefault(); event.stopPropagation(); setQuery('') }
  }

  return <div data-merge="method" onKeyDown={onKeyDown} className={cn('space-y-2', className)}>
    <div className="relative">
      <Search className="pointer-events-none absolute left-2 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
      <Input autoFocus={autoFocus} value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search methods" aria-label="Search methods"
        role="combobox" aria-expanded="true" aria-controls={listId} aria-activedescendant={shown[cursor] ? `${listId}-${shown[cursor]!.id}` : undefined} className="h-8 pl-7 text-small" />
    </div>
    {query.trim() ? null : groups.length > 1
      ? <Tabs ariaLabel="Method group" variant="segmented" value={group} onChange={(id) => setPicked(id as MergeMethodGroup)} className="flex w-full flex-wrap"
        items={groups.map((item) => ({ id: item.id, label: item.label }))} />
      : null}
    {query.trim() ? null : <p className="text-[11px] text-muted-foreground">{MERGE_METHOD_GROUPS.find((item) => item.id === group)?.hint}</p>}
    <div ref={list} id={listId} role="listbox" aria-label="Method" className="max-h-[min(24rem,52vh)] space-y-1 overflow-y-auto pr-0.5">
      {shown.length
        ? shown.map((spec, at) => {
          const current = spec.id === value
          const active = at === cursor
          return <div key={spec.id} id={`${listId}-${spec.id}`} role="option" aria-selected={current} data-active={active} tabIndex={-1}
            onMouseMove={() => { if (!active) setCursor(at) }} onClick={() => choose(spec)}
            className={cn('cursor-pointer rounded-lg border px-2.5 py-2 outline-none transition-colors duration-150',
              current ? 'border-primary bg-primary/10' : active ? 'border-border bg-accent/60' : 'border-transparent hover:bg-accent/40')}>
            <div className="flex items-center gap-2">
              <span className={cn('grid size-6 shrink-0 place-items-center rounded-md', current ? 'bg-primary text-primary-foreground' : 'bg-muted text-muted-foreground')}><OpGlyph method={spec.id as MergeMethodId} /></span>
              <span className="min-w-0 flex-1 truncate text-small font-medium">{spec.label}</span>
              {spec.slow ? <Badge tone="warn" title="Much slower than the others on a large model">slow</Badge> : null}
              {current ? <Check className="size-3.5 shrink-0 text-primary" /> : null}
            </div>
            <p className="mt-1 text-[11px] leading-snug text-muted-foreground">{spec.description}</p>
            <div className="mt-1.5 flex flex-wrap gap-1">
              <Badge title="What α means for this method">α · {spec.alphaLabel}</Badge>
              <Badge>{arity(spec)}</Badge>
              {spec.needsBase ? <Badge tone="accent" title="Needs a base model to measure changes from">base</Badge> : null}
            </div>
          </div>
        })
        : <p className="px-2 py-4 text-center text-small text-muted-foreground">No method matches “{query}”.</p>}
    </div>
  </div>
}
