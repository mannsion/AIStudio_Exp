import { ChevronRight, ClipboardPaste, CopyPlus, Dices, Plus, Trash2 } from 'lucide-react'
import { memo, useCallback, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { ToggleChip } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { NumberBox } from '~/components/ui/number-input'
import { Textarea } from '~/components/ui/textarea'
import { useDraftText } from '~/lib/hooks/use-draft'
import { plural } from '~/lib/format'
import { cn } from '~/lib/utils'
import type { MergeTestPrompt, MergeTestSetup } from '../../contracts/merge'

export const randomSeed = () => Math.floor(Math.random() * 2_147_483_647)
export const newPromptId = () => `p${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`
const newId = newPromptId
const SEED_MAX = 4_294_967_295
const wordsOf = (text: string) => text.trim().split(/\s+/).filter(Boolean).length

/** Sizes worth a quick pick: smaller pictures make faster comparisons, the larger ones show what a merge does to detail. */
const SIZES: { label: string; width: number; height: number }[] = [
  { label: 'Fast 768²', width: 768, height: 768 },
  { label: 'Square 1024', width: 1024, height: 1024 },
  { label: 'Wide 1344×768', width: 1344, height: 768 },
  { label: 'Tall 768×1344', width: 768, height: 1344 },
]

/** One prompt: its text, an optional negative, a seed. Text is saved when the field is left, not on every key. */
const PromptRow = memo(function PromptRow({ prompt, index, canRemove, canCopy, onPatch, onCopy, onRemove }: {
  prompt: MergeTestPrompt; index: number; canRemove: boolean; canCopy: boolean
  onPatch: (id: string, patch: Partial<MergeTestPrompt>) => void
  onCopy: (id: string) => void
  onRemove: (id: string) => void
}) {
  const [negative, setNegative] = useState(Boolean(prompt.negative))
  const text = useDraftText(prompt.prompt, (value) => onPatch(prompt.id, { prompt: value }), { delayMs: null })
  const minus = useDraftText(prompt.negative, (value) => onPatch(prompt.id, { negative: value }), { delayMs: null })
  return <li className="rounded-lg border border-border bg-card p-3 transition-colors focus-within:border-ring/60" data-merge={`prompt:${prompt.id}`}>
    <div className="flex items-start gap-2">
      <span className="mt-1.5 grid size-5 shrink-0 place-items-center rounded-full bg-muted text-[10px] font-medium text-muted-foreground tabular-nums">{index + 1}</span>
      <div className="min-w-0 flex-1 space-y-2">
        <Textarea value={text.value} onChange={(event) => text.onChange(event.target.value)} onFocus={text.onFocus} onBlur={text.onBlur}
          aria-label={`Prompt ${index + 1}`} placeholder="What to draw. Write it the way the engine likes it; every candidate renders the same words." rows={3} className="min-h-16 resize-y" />
        {negative ? <Textarea value={minus.value} onChange={(event) => minus.onChange(event.target.value)} onFocus={minus.onFocus} onBlur={minus.onBlur}
          aria-label={`Negative prompt ${index + 1}`} placeholder="Negative prompt (what to keep out)" rows={2} className="min-h-12 resize-y" /> : null}
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" onClick={() => setNegative(!negative)} aria-expanded={negative}
            className="flex items-center gap-0.5 text-small text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
            <ChevronRight className={cn('size-3 transition-transform duration-150', negative && 'rotate-90')} />Negative prompt
          </button>
          <span className="text-[10px] text-muted-foreground tabular-nums">{plural(wordsOf(text.value), 'word')}</span>
          <span className="ml-auto flex items-center gap-1.5">
            <label className="text-small text-muted-foreground">Seed</label>
            <NumberBox value={prompt.seed} min={0} max={SEED_MAX} integer ariaLabel={`Seed of prompt ${index + 1}`} onCommit={(value) => onPatch(prompt.id, { seed: value })} className="w-28" />
            <Button type="button" variant="ghost" size="icon-sm" onClick={() => onPatch(prompt.id, { seed: randomSeed() })} aria-label="Pick a new seed" title="A new random seed (its old renders stay)"><Dices className="size-3.5" /></Button>
          </span>
        </div>
      </div>
      <div className="flex shrink-0 flex-col">
        <Button type="button" variant="ghost" size="icon-sm" disabled={!canCopy} onClick={() => onCopy(prompt.id)} aria-label="Duplicate this prompt" title="Duplicate with a new seed"><CopyPlus className="size-3.5" /></Button>
        <Button type="button" variant="ghost" size="icon-sm" disabled={!canRemove} onClick={() => onRemove(prompt.id)} aria-label="Remove this prompt" title="Remove (its renders stay in the list)"><Trash2 className="size-3.5" /></Button>
      </div>
    </div>
  </li>
})

/**
 * The test prompts and the sampling every candidate is rendered with. Every candidate sees the same prompts and seeds, so a
 * difference between two columns is the merge. Empty size and sampling boxes use the engine's own defaults. "Paste a list" adds
 * one prompt per non-empty line.
 */
export function PromptEditor({ prompts, setup, onChange, max, settingsOnly = false }: {
  prompts: MergeTestPrompt[]
  setup: MergeTestSetup
  onChange: (prompts: MergeTestPrompt[], setup: MergeTestSetup) => void
  max: number
  /** only the picture settings (the board takes the prompts themselves) */
  settingsOnly?: boolean
}) {
  const [pasting, setPasting] = useState(false)
  const [pasted, setPasted] = useState('')
  const patch = useCallback((id: string, change: Partial<MergeTestPrompt>) => onChange(prompts.map((prompt) => (prompt.id === id ? { ...prompt, ...change } : prompt)), setup), [prompts, setup, onChange])
  const copy = useCallback((id: string) => {
    const at = prompts.findIndex((prompt) => prompt.id === id)
    if (at < 0 || prompts.length >= max) return
    const next = [...prompts]
    next.splice(at + 1, 0, { ...prompts[at], id: newId(), seed: randomSeed() })
    onChange(next, setup)
  }, [prompts, setup, max, onChange])
  const remove = useCallback((id: string) => onChange(prompts.filter((prompt) => prompt.id !== id), setup), [prompts, setup, onChange])
  const add = () => onChange([...prompts, { id: newId(), prompt: '', negative: '', seed: randomSeed() }], setup)
  const lines = pasted.split('\n').map((line) => line.trim()).filter(Boolean)
  const addPasted = () => {
    const room = Math.max(0, max - prompts.length)
    onChange([...prompts, ...lines.slice(0, room).map((line) => ({ id: newId(), prompt: line, negative: '', seed: randomSeed() }))], setup)
    setPasted('')
    setPasting(false)
  }
  const size = (key: keyof MergeTestSetup, label: string, props: { min?: number; max?: number; integer?: boolean; step?: number; placeholder?: string }) => <FormField label={label} size="sm">
    <NumberBox value={setup[key] as number | null} allowEmpty ariaLabel={label} placeholder={props.placeholder ?? 'Engine default'} className="w-full" {...props}
      onCommit={(value) => onChange(prompts, { ...setup, [key]: value })} />
  </FormField>

  return <div className="space-y-3">
    {settingsOnly ? null : prompts.length
      ? <ol className="space-y-2">{prompts.map((prompt, index) => <PromptRow key={prompt.id} prompt={prompt} index={index} canRemove={prompts.length > 1} canCopy={prompts.length < max}
        onPatch={patch} onCopy={copy} onRemove={remove} />)}</ol>
      : <EmptyState variant="inline" title="No test prompts yet.">Add one: it is drawn once per candidate.</EmptyState>}
    {settingsOnly ? null : <div className="flex flex-wrap items-center gap-2">
      <Button type="button" variant="outline" size="sm" disabled={prompts.length >= max} onClick={add}><Plus className="size-3.5" />Add prompt</Button>
      <Button type="button" variant={pasting ? 'secondary' : 'outline'} size="sm" disabled={prompts.length >= max} aria-expanded={pasting} onClick={() => setPasting(!pasting)}><ClipboardPaste className="size-3.5" />Paste a list</Button>
      <span className="text-small text-muted-foreground tabular-nums">{prompts.length} of {max}</span>
    </div>}
    {!settingsOnly && pasting ? <div className="space-y-2 rounded-lg border border-border bg-muted/20 p-3">
      <Textarea value={pasted} onChange={(event) => setPasted(event.target.value)} rows={5} aria-label="Prompts, one per line" data-autofocus placeholder="One prompt per line. Each gets its own seed." className="resize-y" />
      <div className="flex items-center gap-2">
        <Button type="button" size="sm" disabled={!lines.length} onClick={addPasted}>Add {plural(Math.min(lines.length, Math.max(0, max - prompts.length)), 'prompt')}</Button>
        <Button type="button" variant="ghost" size="sm" onClick={() => { setPasted(''); setPasting(false) }}>Cancel</Button>
        {lines.length > max - prompts.length ? <span className="text-small text-muted-foreground">Only {Math.max(0, max - prompts.length)} fit.</span> : null}
      </div>
    </div> : null}

    <fieldset className="rounded-lg border border-border p-3">
      <legend className="px-1 text-small font-medium">Sampling for every test render</legend>
      <div className="mb-2 flex flex-wrap items-center gap-1.5">
        {SIZES.map((item) => <ToggleChip key={item.label} active={setup.width === item.width && setup.height === item.height} className="text-small"
          onClick={() => onChange(prompts, { ...setup, width: item.width, height: item.height })}>{item.label}</ToggleChip>)}
        <ToggleChip active={setup.width === null && setup.height === null} className="text-small" onClick={() => onChange(prompts, { ...setup, width: null, height: null })} title="The size the engine line recommends">Engine size</ToggleChip>
      </div>
      <div className="grid grid-cols-2 gap-x-3 gap-y-2 sm:grid-cols-3 lg:grid-cols-5">
        {size('width', 'Width', { min: 64, max: 8192, integer: true, step: 64 })}
        {size('height', 'Height', { min: 64, max: 8192, integer: true, step: 64 })}
        {size('steps', 'Steps', { min: 1, max: 200, integer: true })}
        {size('cfg', 'CFG', { min: 0, max: 30, step: 0.5 })}
        <FormField label="Sampler" size="sm">
          <SamplerBox value={setup.sampler} onCommit={(value) => onChange(prompts, { ...setup, sampler: value })} />
        </FormField>
      </div>
      <p className="mt-2 text-[10px] text-muted-foreground">Leave a box empty to use what the engine line recommends. Smaller pictures make faster comparisons.</p>
    </fieldset>
  </div>
}

function SamplerBox({ value, onCommit }: { value: string | null; onCommit: (value: string | null) => void }) {
  const draft = useDraftText(value ?? '', (text) => onCommit(text.trim() || null), { delayMs: null })
  return <input value={draft.value} onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} aria-label="Sampler" placeholder="Engine default"
    className="h-6 w-full min-w-0 rounded border border-input bg-background px-1.5 text-small outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30" />
}
