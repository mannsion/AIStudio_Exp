import { useState } from 'react'
import type { Kind, LoraVariant, ModelRecord } from '../../../core/src/types.ts'
import type { ModelSizes } from '../../../core/src/sizes.ts'
import type { ModelSampling, SamplingRecipe } from '../../../core/src/sampling.ts'
import type { Evidence, LearningState, ModelProfile, ProfileField } from '../../../core/src/profile.ts'
import type { RecordPatch } from '../../../server/src/contract.ts'
import { cn } from '../lib/utils.ts'
import { Badge } from '../primitives/badge.tsx'
import { Button } from '../primitives/button.tsx'
import { Input } from '../primitives/input.tsx'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '../primitives/select.tsx'
import type { FacetOption } from './facet-filters.tsx'
import { FamilyBadge } from './family-badge.tsx'
import { KindBadge } from './kind-badge.tsx'
import { PrecisionBadge } from './precision-badge.tsx'

const LORA_VARIANTS: LoraVariant[] = ['lora', 'locon', 'loha', 'lokr', 'dora', 'ia3', 'full-diff', 'unknown']
const UNSET = '__unset__'

/** The editable fields as typed (tags and trigger words comma-separated, size as strings), before they are saved. */
export type InspectorDraft = {
  kind?: Kind
  family: string
  variant?: LoraVariant
  tags: string
  triggerWords: string
  notes: string
  /** empty = automatic (no size override) */
  sizeWidth: string
  sizeHeight: string
  /** empty = automatic (no recipe override) */
  recipeSteps: string
  recipeCfg: string
  recipeSampler: string
  recipeScheduler: string
}

/** A record's current values as a draft (nothing changed yet). */
export function inspectorDraftOf(record: ModelRecord): InspectorDraft {
  return {
    kind: record.overrides.kind,
    family: record.overrides.family ?? '',
    variant: record.overrides.variant,
    tags: record.tags.join(', '),
    triggerWords: record.triggerWords.join(', '),
    notes: record.notes ?? '',
    sizeWidth: record.overrides.sizes ? String(record.overrides.sizes.native[0]) : '',
    sizeHeight: record.overrides.sizes ? String(record.overrides.sizes.native[1]) : '',
    recipeSteps: record.overrides.sampling?.steps != null ? String(record.overrides.sampling.steps) : '',
    recipeCfg: record.overrides.sampling?.cfg != null ? String(record.overrides.sampling.cfg) : '',
    recipeSampler: record.overrides.sampling?.sampler ?? '',
    recipeScheduler: record.overrides.sampling?.schedule?.kind === 'scheduler' ? record.overrides.sampling.schedule.scheduler : '',
  }
}

export type ModelInspectorProps = {
  record: ModelRecord
  /** the resolved sizes for this model (`ModelView.sizes`), shown read-only alongside the override */
  sizes?: ModelSizes | null
  /** the resolved sampling recipe (`ModelView.sampling`) and where it came from */
  sampling?: ModelSampling | null
  /** what the model assistant learned from the model's page (`ModelView.profile`) */
  profile?: ModelProfile | null
  learning?: LearningState
  onLearn?: () => void
  learnBusy?: boolean
  learnError?: string
  availableKinds?: FacetOption<Kind>[]
  onSave: (patch: RecordPatch) => void
  saving?: boolean
  /** unsaved edits (controlled, so a host can keep them across visits); `undefined` = none yet */
  draft?: InspectorDraft
  onDraftChange?: (draft: InspectorDraft) => void
  className?: string
}

export function ModelInspector({ record, sizes, sampling, profile, learning, onLearn, learnBusy, learnError, availableKinds, onSave, saving, draft, onDraftChange, className }: ModelInspectorProps) {
  const { classification } = record
  const [ownDraft, setOwnDraft] = useState<InspectorDraft | undefined>(undefined)
  const saved = inspectorDraftOf(record)
  const current = (onDraftChange ? draft : ownDraft) ?? saved
  const update = (patch: Partial<InspectorDraft>) => (onDraftChange ?? setOwnDraft)({ ...current, ...patch })
  const { kind: kindOverride, family: familyOverride, variant: variantOverride, tags, triggerWords, notes, sizeWidth, sizeHeight, recipeSteps, recipeCfg, recipeSampler, recipeScheduler } = current

  const parsedTags = tags.split(',').map((tag) => tag.trim()).filter(Boolean)
  const parsedWords = triggerWords.split(',').map((word) => word.trim()).filter(Boolean)
  const dirty = (Object.keys(saved) as (keyof InspectorDraft)[]).some((field) => (current[field] ?? '') !== (saved[field] ?? ''))

  const handleSave = () => {
    const width = Number(sizeWidth)
    const height = Number(sizeHeight)
    const sizeOverride = sizeWidth.trim() && sizeHeight.trim() && width > 0 && height > 0 ? { native: [width, height] as [number, number] } : null
    const steps = Number(recipeSteps)
    const cfg = Number(recipeCfg)
    const touched = recipeSteps.trim() || recipeCfg.trim() || recipeSampler.trim() || recipeScheduler.trim()
    // Start from the resolved recipe so a flow schedule or "no negative prompt" is kept; replace only what was typed.
    const base: SamplingRecipe = record.overrides.sampling ?? (sampling ? { steps: sampling.steps, cfg: sampling.cfg, sampler: sampling.sampler, schedule: sampling.schedule, negative: sampling.negative, loraStrength: sampling.loraStrength } : { steps: null, cfg: null, sampler: null, schedule: null })
    const samplingOverride: SamplingRecipe | null = touched
      ? {
        ...base,
        steps: recipeSteps.trim() && steps > 0 ? Math.round(steps) : null,
        cfg: recipeCfg.trim() && cfg >= 0 ? cfg : null,
        sampler: recipeSampler.trim() || null,
        schedule: recipeScheduler.trim() ? { kind: 'scheduler', scheduler: recipeScheduler.trim() } : base.schedule,
      }
      : null
    onSave({
      overrides: { kind: kindOverride ?? null, family: familyOverride || null, variant: variantOverride ?? null, sizes: sizeOverride, sampling: samplingOverride },
      tags: parsedTags,
      triggerWords: parsedWords,
      notes,
    })
  }

  return (
    <div className={cn('flex flex-col gap-4', className)}>
      <section className="flex flex-col gap-2">
        <h3 className="text-small font-medium text-muted-foreground">Classification</h3>
        <div className="flex flex-wrap items-center gap-1.5">
          <KindBadge kind={classification.kind} />
          {classification.family && <FamilyBadge family={classification.family} />}
          <PrecisionBadge precision={classification.precision?.dominant ?? null} mixed={classification.precision?.mixed} scaled={classification.precision?.scaled} />
          <Badge variant="outline">{Math.round(classification.confidence * 100)}% confidence</Badge>
        </div>

        {classification.claims.length > 0 && (
          <div className="flex flex-col gap-1 rounded-md border border-border p-2 text-small">
            {classification.claims.map((claim, index) => (
              <div key={index} className="flex items-center justify-between gap-2 text-muted-foreground">
                <span><span className="text-foreground">{claim.attr}</span> = {claim.value}</span>
                <span className="shrink-0 font-mono text-micro">{claim.from} · {claim.weight.toFixed(2)}</span>
              </div>
            ))}
          </div>
        )}

        {classification.conflicts.length > 0 && (
          <div className="flex flex-col gap-1 rounded-md border border-destructive/30 bg-destructive/5 p-2 text-small text-destructive">
            {classification.conflicts.map((conflict, index) => <p key={index}>{conflict}</p>)}
          </div>
        )}
      </section>

      <section className="flex flex-col gap-2">
        <h3 className="text-small font-medium text-muted-foreground">Overrides</h3>
        <div className="flex flex-wrap gap-2">
          <Select value={kindOverride ?? UNSET} onValueChange={(value) => update({ kind: value === UNSET ? undefined : (value as Kind) })}>
            <SelectTrigger size="sm" aria-label="Kind override"><SelectValue placeholder="Kind" /></SelectTrigger>
            <SelectContent>
              <SelectItem value={UNSET}>Detected: {classification.kind}</SelectItem>
              {(availableKinds ?? []).map((option) => <SelectItem key={option.value} value={option.value}>{option.label}</SelectItem>)}
            </SelectContent>
          </Select>
          <Input value={familyOverride} onChange={(event) => update({ family: event.target.value })} placeholder={`Detected: ${classification.family ?? '—'}`} className="w-48" />
          {classification.kind === 'lora' && (
            <Select value={variantOverride ?? UNSET} onValueChange={(value) => update({ variant: value === UNSET ? undefined : (value as LoraVariant) })}>
              <SelectTrigger size="sm" aria-label="Variant override"><SelectValue placeholder="Variant" /></SelectTrigger>
              <SelectContent>
                <SelectItem value={UNSET}>Detected: {classification.variant ?? 'unknown'}</SelectItem>
                {LORA_VARIANTS.map((variant) => <SelectItem key={variant} value={variant}>{variant}</SelectItem>)}
              </SelectContent>
            </Select>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="text-small text-muted-foreground">Default size</span>
          <Input
            value={sizeWidth}
            onChange={(event) => update({ sizeWidth: event.target.value.replace(/[^0-9]/g, '') })}
            placeholder={sizes ? String(sizes.native[0]) : 'auto'}
            className="w-20"
            aria-label="Default width"
          />
          <span className="text-muted-foreground">×</span>
          <Input
            value={sizeHeight}
            onChange={(event) => update({ sizeHeight: event.target.value.replace(/[^0-9]/g, '') })}
            placeholder={sizes ? String(sizes.native[1]) : 'auto'}
            className="w-20"
            aria-label="Default height"
          />
          {(sizeWidth || sizeHeight) && (
            <Button variant="ghost" size="sm" onClick={() => update({ sizeWidth: '', sizeHeight: '' })}>Clear</Button>
          )}
        </div>

        {sizes && (
          <div className="flex flex-col gap-1 rounded-md border border-border p-2 text-small text-muted-foreground">
            <span>{sizes.sizes.map(([w, h]) => `${w}×${h}`).join(' · ')} — {sizes.basis}</span>
            {sizes.note && <span className="text-micro">{sizes.note}</span>}
            {sizes.sources.length > 0 && (
              <span className="text-micro">
                {sizes.sources.map((source, index) => (
                  <span key={index}>
                    {index > 0 && ', '}
                    {source.url ? <a href={source.url} target="_blank" rel="noreferrer" className="underline">{source.label}</a> : source.label}
                  </span>
                ))}
              </span>
            )}
          </div>
        )}
      </section>

      <section className="flex flex-col gap-2">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-small font-medium text-muted-foreground">Model profile</h3>
          {onLearn && (
            <Button variant="outline" size="sm" onClick={onLearn} disabled={learnBusy || learning?.state === 'off' || learning?.state === 'running' || learning?.state === 'pending'}>
              {learnBusy ? 'Queuing…' : 'Learn again'}
            </Button>
          )}
        </div>
        <div className="flex flex-col gap-1 text-small text-muted-foreground">
          <span>{learningText(learning)}</span>
          {learnError && <span className="text-destructive">{learnError}</span>}
          {profile?.summary && <p className="text-foreground">{profile.summary}</p>}
        </div>
        {profile && (
          <div className="flex flex-col gap-2 rounded-md border border-border p-2 text-small">
            {profileFields(profile).map(({ label, text, field }) => (
              <div key={label} className="flex flex-col gap-0.5">
                <span><span className="text-muted-foreground">{label}:</span> {text}</span>
                <EvidenceLinks evidence={field.evidence} />
              </div>
            ))}
            {(profile.warnings ?? []).map((warning, index) => (
              <div key={index} className="flex flex-col gap-0.5">
                <span className="text-foreground">Warning: {warning.value}</span>
                <EvidenceLinks evidence={warning.evidence} />
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="flex flex-col gap-2">
        <h3 className="text-small font-medium text-muted-foreground">Sampling recipe</h3>
        {sampling ? (
          <div className="flex flex-col gap-1 rounded-md border border-border p-2 text-small text-muted-foreground">
            <span>{recipeText(sampling)} — {sampling.basis}</span>
            {sampling.note && <span className="text-micro">{sampling.note}</span>}
            {sampling.sources.length > 0 && (
              <span className="text-micro">
                {sampling.sources.map((source, index) => (
                  <span key={index}>
                    {index > 0 && ', '}
                    {source.url ? <a href={source.url} target="_blank" rel="noreferrer" className="underline">{source.label}</a> : source.label}
                  </span>
                ))}
              </span>
            )}
          </div>
        ) : (
          <span className="text-small text-muted-foreground">No recipe is known for this model yet.</span>
        )}
        <div className="grid grid-cols-2 gap-2">
          <Input value={recipeSteps} onChange={(event) => update({ recipeSteps: event.target.value })} inputMode="numeric" placeholder={sampling?.steps != null ? `Steps ${sampling.steps}` : 'Steps'} aria-label="Steps override" />
          <Input value={recipeCfg} onChange={(event) => update({ recipeCfg: event.target.value })} inputMode="decimal" placeholder={sampling?.cfg != null ? `CFG ${sampling.cfg}` : 'CFG'} aria-label="CFG override" />
          <Input value={recipeSampler} onChange={(event) => update({ recipeSampler: event.target.value })} placeholder={sampling?.sampler ? `Sampler ${sampling.sampler}` : 'Sampler'} aria-label="Sampler override" />
          <Input value={recipeScheduler} onChange={(event) => update({ recipeScheduler: event.target.value })} placeholder="Scheduler" aria-label="Scheduler override" />
        </div>
        {(recipeSteps || recipeCfg || recipeSampler || recipeScheduler) && (
          <Button variant="ghost" size="sm" className="self-start" onClick={() => update({ recipeSteps: '', recipeCfg: '', recipeSampler: '', recipeScheduler: '' })}>Clear override</Button>
        )}
      </section>

      <section className="flex flex-col gap-2">
        <h3 className="text-small font-medium text-muted-foreground">Tags</h3>
        <Input value={tags} onChange={(event) => update({ tags: event.target.value })} placeholder="comma, separated, tags" />
      </section>

      <section className="flex flex-col gap-2">
        <h3 className="text-small font-medium text-muted-foreground">Trigger words</h3>
        <Input value={triggerWords} onChange={(event) => update({ triggerWords: event.target.value })} placeholder="comma, separated, words" />
      </section>

      <section className="flex flex-col gap-2">
        <h3 className="text-small font-medium text-muted-foreground">Notes</h3>
        <textarea
          value={notes}
          onChange={(event) => update({ notes: event.target.value })}
          rows={3}
          className="w-full rounded-md border border-input bg-background p-2 text-ui text-foreground outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/50"
        />
      </section>

      <Button onClick={handleSave} disabled={!dirty || saving} className="self-start">
        {saving ? 'Saving…' : 'Save changes'}
      </Button>
    </div>
  )
}

function EvidenceLinks({ evidence }: { evidence: Evidence[] }) {
  if (evidence.length === 0) return null
  return (
    <span className="text-micro text-muted-foreground">
      {evidence.map((item, index) => (
        <span key={index}>
          {index > 0 && ', '}
          <a href={item.url} target="_blank" rel="noreferrer" className="underline" title={item.quote}>{hostOf(item.url)}</a>
        </span>
      ))}
    </span>
  )
}

function hostOf(url: string): string {
  try {
    return new URL(url).hostname
  } catch {
    return url
  }
}

function learningText(learning: LearningState | undefined): string {
  if (!learning) return 'Not read yet.'
  switch (learning.state) {
    case 'off': return 'The model assistant is off. Turn it on in Settings › AI providers.'
    case 'pending': return 'Waiting to read this model\'s page.'
    case 'running': return 'Reading this model\'s page now.'
    case 'done': return `Read on ${learning.at.slice(0, 10)}.`
    case 'failed': return `Could not read this model after ${learning.attempts} tries${learning.error ? `: ${learning.error}` : '.'}`
  }
}

function recipeText(recipe: SamplingRecipe): string {
  const parts = [
    recipe.steps != null ? `${recipe.steps} steps` : null,
    recipe.cfg != null ? `CFG ${recipe.cfg}` : null,
    recipe.sampler,
    recipe.schedule ? (recipe.schedule.kind === 'scheduler' ? recipe.schedule.scheduler : 'flow schedule') : null,
    recipe.negative === false ? 'no negative prompt' : null,
  ].filter(Boolean)
  return parts.length > 0 ? parts.join(' · ') : 'No settings'
}

function profileFields(profile: ModelProfile): { label: string; text: string; field: ProfileField<unknown> }[] {
  const rows: { label: string; text: string; field: ProfileField<unknown> }[] = []
  if (profile.recipe) rows.push({ label: 'Recipe', text: recipeText(profile.recipe.value), field: profile.recipe })
  if (profile.sizes) rows.push({ label: 'Sizes', text: profile.sizes.value.sizes.map(([w, h]) => `${w}×${h}`).join(' · '), field: profile.sizes })
  if (profile.triggerWords) rows.push({ label: 'Trigger words', text: profile.triggerWords.value.join(', ') || 'none', field: profile.triggerWords })
  if (profile.promptStyle) rows.push({ label: 'Prompt style', text: profile.promptStyle.value, field: profile.promptStyle })
  if (profile.negative) rows.push({ label: 'Negative prompt', text: profile.negative.value, field: profile.negative })
  if (profile.loraStrength) {
    const { min, max, recommended } = profile.loraStrength.value
    rows.push({ label: 'LoRA strength', text: [recommended != null ? `use ${recommended}` : null, min != null || max != null ? `range ${min ?? '?'} to ${max ?? '?'}` : null].filter(Boolean).join(', ') || 'unspecified', field: profile.loraStrength })
  }
  if (profile.derivedFrom) rows.push({ label: 'Derived from', text: profile.derivedFrom.value, field: profile.derivedFrom })
  return rows
}
