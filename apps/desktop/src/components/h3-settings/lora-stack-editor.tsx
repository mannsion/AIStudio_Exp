import { ArrowDown, ArrowUp, Plus, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Input } from '~/components/ui/input'
import { LoraStrengthInput } from '~/components/models/lora-chip'
import { EmptyState } from '~/components/ui/empty-state'

/** `strength` null: follow the LoRA's page recommendation (else 1); a number is one the user set. */
export type LoraEntry = { name: string; strength: number | null }
/** An installed LoRA the stack can add (what a plugin's look options list for the engine). */
export type LoraChoice = { name: string; title: string; trigger: string[]; strength?: { recommended: number | null } | null }

/** The strength a LoRA follows from its page (within the slider's -2..2), else 1; `page` says whether the page gave one. */
const pageStrength = (lora: LoraChoice | undefined): { value: number; page: boolean } => {
  const wanted = lora?.strength?.recommended
  return typeof wanted === 'number' && Number.isFinite(wanted) ? { value: Math.min(2, Math.max(-2, wanted)), page: true } : { value: 1, page: false }
}

/**
 * A LoRA stack: the entries in order (strength slider and number, move, remove) and a search over the engine's
 * installed LoRAs to add one. `options` is what the caller fetched for the engine (`{ loras }`).
 */
export function LoraStackEditor<T extends LoraEntry = LoraEntry>({ value, onChange, options, disabled = false, follow = false }: {
  value: T[]; onChange: (value: T[]) => void; options: { loras: LoraChoice[] } | undefined; disabled?: boolean
  /** true: an added LoRA follows its page (strength null) until the user sets one, and a Page button returns it; false: strengths are always numbers. */
  follow?: boolean
}) {
  const [query, setQuery] = useState('')
  const installed = options?.loras ?? []
  const matches = useMemo(() => {
    const needle = query.trim().toLowerCase()
    const used = new Set(value.map((entry) => entry.name))
    return installed.filter((lora) => !used.has(lora.name) && (!needle || `${lora.name} ${lora.title} ${lora.trigger.join(' ')}`.toLowerCase().includes(needle))).slice(0, 8)
  }, [installed, query, value])
  const titleOf = (name: string) => installed.find((lora) => lora.name === name)?.title || name.split('/').pop() || name
  const set = (index: number, patch: Partial<LoraEntry>) => onChange(value.map((entry, at) => at === index ? { ...entry, ...patch } as T : entry))
  const move = (index: number, by: -1 | 1) => {
    const next = [...value], target = index + by
    if (target < 0 || target >= next.length) return
    ;[next[index], next[target]] = [next[target]!, next[index]!]
    onChange(next)
  }
  return <div className="space-y-2">
    {value.length ? <ul className="space-y-1.5">{value.map((entry, index) => { const page = pageStrength(installed.find((lora) => lora.name === entry.name)), shown = entry.strength ?? page.value; return <li key={entry.name} className="flex items-center gap-1.5 rounded-md border border-border bg-background px-2 py-1.5">
      <span className="min-w-0 flex-1 truncate text-small" title={entry.name}>{titleOf(entry.name)}{installed.some((lora) => lora.name === entry.name) ? '' : ' (not installed)'}</span>
      <input type="range" min={-2} max={2} step={0.05} aria-label={`${titleOf(entry.name)} strength`} disabled={disabled} value={shown} onChange={(event) => set(index, { strength: Number(event.target.value) })} className={`h-5 w-24 accent-primary${entry.strength === null ? ' opacity-50' : ''}`} />
      <LoraStrengthInput name={entry.name} disabled={disabled} value={shown} onChange={(strength) => set(index, { strength })} className={`h-7 w-16${entry.strength === null ? ' text-muted-foreground' : ''}`} />
      {entry.strength === null ? <span className="w-14 shrink-0 text-[10px] text-muted-foreground" title="Follows the LoRA's page; set a strength to override">{page.page ? `page ${shown}` : 'default 1'}</span>
        : follow ? <button type="button" disabled={disabled} onClick={() => set(index, { strength: null })} title="Follow the LoRA's page again" className="w-14 shrink-0 rounded text-[10px] text-primary hover:bg-accent">Page</button> : null}
      <button type="button" aria-label="Move up" disabled={disabled || index === 0} onClick={() => move(index, -1)} className="grid size-6 place-items-center rounded hover:bg-accent disabled:opacity-30"><ArrowUp className="size-3.5" /></button>
      <button type="button" aria-label="Move down" disabled={disabled || index === value.length - 1} onClick={() => move(index, 1)} className="grid size-6 place-items-center rounded hover:bg-accent disabled:opacity-30"><ArrowDown className="size-3.5" /></button>
      <button type="button" aria-label={`Remove ${titleOf(entry.name)}`} disabled={disabled} onClick={() => onChange(value.filter((_, at) => at !== index))} className="grid size-6 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-destructive"><X className="size-3.5" /></button>
    </li> })}</ul> : <EmptyState variant="inline" title="No LoRAs." />}
    <Input value={query} disabled={disabled} onChange={(event) => setQuery(event.target.value)} placeholder="Search installed LoRAs to add" aria-label="Search LoRAs" className="h-8 text-small" />
    {installed.length === 0 ? <p className="text-[10px] text-muted-foreground">This engine has no LoRAs installed.</p>
      : matches.length ? <ul className="max-h-36 space-y-0.5 overflow-y-auto rounded-md border border-border p-1">{matches.map((lora) => <li key={lora.name}>
        <button type="button" disabled={disabled} onClick={() => { onChange([...value, { name: lora.name, strength: follow ? null : pageStrength(lora).value } as T]); setQuery('') }} className="flex w-full items-center gap-1.5 rounded px-1.5 py-1 text-left text-small hover:bg-accent">
          <Plus className="size-3 shrink-0 text-primary" /><span className="min-w-0 flex-1 truncate">{lora.title || lora.name}</span>
          {lora.trigger.length ? <span className="max-w-[40%] shrink-0 truncate text-[10px] text-muted-foreground" title={lora.trigger.join(', ')}>{lora.trigger.join(', ')}</span> : null}
        </button>
      </li>)}</ul> : <p className="text-[10px] text-muted-foreground">No match.</p>}
  </div>
}
