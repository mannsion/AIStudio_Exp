import { type ReactNode, useId } from 'react'
import { FormField } from '~/components/forms/field'
import { ToggleChip } from '~/components/ui/badge'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { cn } from '~/lib/utils'
import type { H3Tuning } from '~/lib/video/types'
import { LoraStackEditor, type LoraChoice } from './lora-stack-editor'
import { H3ModeCards, type H3ModeInfo } from './mode-cards'
import { H3SamplingFields } from './sampling-fields'

/** What the panel edits: the H3 tuning of a clip without its canvas, length and seed (Scratch's `ScratchVideo` fits), plus the optional style embeddings and draft/final quality. */
export type H3SettingsValue = Pick<H3Tuning, 'mode' | 'steps' | 'sampler' | 'scheduler' | 'shift' | 'attention' | 'sparse' | 'refDetail' | 'loras'> & {
  embeddings?: string[]
  quality?: 'draft' | 'final'
}

export type H3SparseValue = Exclude<H3SettingsValue['sparse'], false | null>
/** Where a freshly chosen sparse method starts (the share of steps it skips at the start and where it stops). */
export const H3_SPARSE_DEFAULT: Omit<H3SparseValue, 'method'> = { value: 0.5, start: 0.2, end: 1 }

export const stepsInput = (value: number | null | undefined, onChange: (value: number | null) => void, placeholder = 'Auto', id?: string) =>
  <NumberBox id={id} ariaLabel="Steps" allowEmpty integer min={1} max={150} className="h-9 w-28" placeholder={placeholder} value={value ?? null} onCommit={onChange} />

const numberInput = (value: number, onChange: (value: number) => void, min: number, max: number, step: number, label: string) =>
  <NumberBox ariaLabel={label} className="h-8 w-24" value={value} min={min} max={max} step={step} onCommit={onChange} />

/**
 * The H3 settings of a clip: the mode cards, steps, reference detail, attention, sparse attention, optionally sampler,
 * scheduler and shifts, the style embeddings and the LoRA stack. Data fetching stays with the caller (props), so no plugin
 * code leaks in. `onChange` gets only the fields that changed.
 * - `stepsFields`: replaces the one Steps field (Film has its own draft and final).
 * - `sparseDetail` false: sparse attention is a plain mode's/on/off choice (any sparse value means on; `H3_SPARSE_DEFAULT` with `sol-attn` is made when switched on).
 * - `advanced` false: no sampler, scheduler or shift fields.
 */
export function H3SettingsPanel({ value, onChange, modes, modesError, onDownload, loraOptions, embeddings, showQuality = false, advanced = true, sparseDetail = true, stepsFields, loraHint, onFindLoras, error, followLoras = false }: {
  /** true: a LoRA added follows its page's strength (stored as null) until the user sets one */
  followLoras?: boolean
  value: H3SettingsValue
  onChange: (change: Partial<H3SettingsValue>) => void
  modes: H3ModeInfo[] | undefined
  modesError?: ReactNode
  onDownload: (modeId: string) => void
  loraOptions: { loras: LoraChoice[] } | undefined
  /** The style embeddings shipped with H3 the words may use; shown as a picker when given. */
  embeddings?: { name: string; title?: string }[]
  showQuality?: boolean
  advanced?: boolean
  sparseDetail?: boolean
  stepsFields?: ReactNode
  loraHint?: string
  onFindLoras?: () => void
  error?: ReactNode
}) {
  const uid = useId()
  const mode = modes?.find((item) => item.id === value.mode) ?? modes?.[0]
  const sparseKey = value.sparse === null ? '' : value.sparse === false ? 'off' : sparseDetail ? value.sparse.method : 'on'
  const setSparse = (key: string) => {
    if (key === '') onChange({ sparse: null })
    else if (key === 'off') onChange({ sparse: false })
    else if (key === 'on') onChange({ sparse: { method: 'sol-attn', ...H3_SPARSE_DEFAULT } })
    else onChange({ sparse: { ...H3_SPARSE_DEFAULT, ...(value.sparse ? { value: value.sparse.value, start: value.sparse.start, end: value.sparse.end } : {}), method: key as H3SparseValue['method'] } })
  }
  const sparse = value.sparse
  const embeds = value.embeddings ?? []
  return <div className="space-y-4">
    <H3ModeCards modes={modes} chosen={value.mode} onChoose={(id) => onChange({ mode: id })} onDownload={onDownload} error={modesError} />
    {showQuality ? <FormField size="sm" label="Quality" htmlFor={`${uid}-quality`} hint="Draft is quick to review; final is the full recipe.">
      <Select id={`${uid}-quality`} value={value.quality ?? 'draft'} onChange={(event) => onChange({ quality: event.target.value as 'draft' | 'final' })}><option value="draft">Draft</option><option value="final">Final</option></Select>
    </FormField> : null}
    <div className={cn('grid gap-4', stepsFields ? 'sm:grid-cols-3' : 'sm:grid-cols-2')}>
      {stepsFields ?? <FormField size="sm" label="Steps" htmlFor={`${uid}-steps`} hint={mode ? `Empty: ${mode.steps.frames[value.quality ?? 'draft']}.` : undefined}>{stepsInput(value.steps, (steps) => onChange({ steps: steps === null ? null : Math.min(60, steps) }), mode ? String(mode.steps.frames[value.quality ?? 'draft']) : 'Auto', `${uid}-steps`)}</FormField>}
      <FormField size="sm" label="Reference detail" htmlFor={`${uid}-detail`} hint="For shots made from anchors alone. Max: sharper identity, slower."><Select id={`${uid}-detail`} value={value.refDetail} onChange={(event) => onChange({ refDetail: event.target.value as H3SettingsValue['refDetail'] })}><option value="match">Match</option><option value="max">Max</option></Select></FormField>
    </div>
    <div className="grid gap-4 sm:grid-cols-2">
      <FormField size="sm" label="Attention" htmlFor={`${uid}-attention`} hint="Fast INT8 attention is about twice as fast on an RTX 4090 with no visible change.">
        <Select id={`${uid}-attention`} value={value.attention ?? ''} onChange={(event) => onChange({ attention: event.target.value === '' ? null : event.target.value as 'kitchen' | 'pytorch' })}>
          <option value="">The mode's ({mode?.attention === 'pytorch' ? 'exact' : 'fast INT8'})</option>
          <option value="kitchen">Fast INT8 (Comfy Kitchen)</option>
          <option value="pytorch">Exact (PyTorch)</option>
        </Select>
      </FormField>
      <FormField size="sm" label="Sparse attention" htmlFor={`${uid}-sparse`} hint="Skips most attention blocks after the first fifth of the steps: faster on long, big shots.">
        <Select id={`${uid}-sparse`} value={sparseKey} onChange={(event) => setSparse(event.target.value)}>
          <option value="">The mode's ({mode?.sparse ?? 'off'})</option>
          {sparseDetail ? <>
            <option value="off">Off (dense)</option>
            <option value="vsa">VSA (FastH3 weights only)</option>
            <option value="sol-attn">Sol-Attn</option>
            <option value="sla">SLA</option>
          </> : <>
            <option value="on">On</option>
            <option value="off">Off</option>
          </>}
        </Select>
      </FormField>
    </div>
    {sparseDetail && sparse ? <div className="grid gap-4 sm:grid-cols-3">
      <FormField size="sm" label="Sparsity" hint="The share of blocks skipped (0–1).">{numberInput(sparse.value, (next) => onChange({ sparse: { ...sparse, value: next } }), 0, 1, 0.05, 'Sparse attention value')}</FormField>
      <FormField size="sm" label="From" hint="Share of the steps before it starts.">{numberInput(sparse.start, (next) => onChange({ sparse: { ...sparse, start: next } }), 0, 1, 0.05, 'Sparse attention start')}</FormField>
      <FormField size="sm" label="Until" hint="Share of the steps it stops at.">{numberInput(sparse.end, (next) => onChange({ sparse: { ...sparse, end: next } }), 0, 1, 0.05, 'Sparse attention end')}</FormField>
    </div> : null}
    {advanced ? <H3SamplingFields value={value} source="mode's" onChange={onChange} /> : null}
    {embeddings && embeddings.length ? <FormField size="sm" label="Style embeddings" hint="Added to the words as embedding:name.">
      <div className="flex flex-wrap gap-1.5">{embeddings.map((item) => {
        const on = embeds.includes(item.name)
        return <ToggleChip key={item.name} active={on} onClick={() => onChange({ embeddings: on ? embeds.filter((name) => name !== item.name) : [...embeds, item.name] })}>{item.title || item.name}</ToggleChip>
      })}</div>
    </FormField> : null}
    <FormField size="sm" label="H3 LoRAs" hint={loraHint ?? 'Applied after the mode\'s own (the turbo modes bring their LoRA).'}>
      <LoraStackEditor value={value.loras} onChange={(loras) => onChange({ loras })} options={loraOptions} follow={followLoras} />
    </FormField>
    {onFindLoras ? <p className="text-small text-muted-foreground">Need another LoRA? <button type="button" onClick={onFindLoras} className="text-primary underline-offset-2 hover:underline">Find H3 models</button></p> : null}
    {error ?? null}
  </div>
}
