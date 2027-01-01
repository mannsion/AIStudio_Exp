import { ArrowDown, ArrowUp, Plus, X } from 'lucide-react'
import { Button } from '~/components/ui/button'
import { Combobox, type ComboboxOption } from '~/components/ui/combobox'
import { LoraStrengthInput } from '~/components/models/lora-chip'
import { loraMatchesModel, sortLoras, type ImageModelOption } from '~/lib/image-inference/catalog'
import { addBase, addGroup, flattenLoras, loraNames, removeLora, setStep, type LoraStep } from '~/lib/image-inference/loras'
import type { AppPolicies } from '~/lib/policies/schema'
import { HIDDEN_BY_NSFW_REASON } from '~/lib/models-policy/policy'
import { useRemembered } from '~/store/app-store'
import { ErrorLine } from '~/components/ui/alert'

/** What a LoRA follows when its strength is null: its page's recommendation clamped to the policy bounds, else the policy default. */
const pageStrength = (option: ImageModelOption | undefined, b: { min: number; max: number; default: number }) => {
  const rec = option?.strength?.recommended
  return typeof rec === 'number' ? Math.min(b.max, Math.max(b.min, rec)) : b.default
}

/** The page's recommended range beside a strength, amber when the chosen strength falls outside it. */
function RangeHint({ option, value }: { option: ImageModelOption | null | undefined; value: number }) {
  const s = option?.strength
  if (!s || (s.min == null && s.max == null)) return null
  const out = (s.min != null && value < s.min - 1e-9) || (s.max != null && value > s.max + 1e-9)
  const text = s.min != null && s.max != null ? `${s.min}–${s.max}` : s.min != null ? `${s.min}+` : `up to ${s.max}`
  return <span className={out ? 'text-small text-amber-700 dark:text-amber-300' : 'text-small text-muted-foreground'} title={s.basis}>
    page: {text}{out ? ' — outside it' : ''}
  </span>
}

const fileName = (name: string) => name.split('/').pop() ?? name

/**
 * The LoRA tree of one engine choice: an ordered chain of steps, each a single base LoRA or a merged group whose
 * members share the group's strength. Rows: base (picker, strength, move, remove) or a group (its own strength, a
 * member row per LoRA with a share slider, add/remove member). "Add base" and "Add group" append new steps; past
 * `policies.images.loras.experimental` LoRAs total it warns. Effective weight per LoRA (`flattenLoras`) and the
 * stack's total are shown at the bottom.
 */
export function LoraTreeEditor({
  id, policies, model, loras, hidden, value, onChange,
}: {
  id: string
  policies: AppPolicies
  /** The chosen model, for family ordering/matching (null: unordered). */
  model: ImageModelOption | null
  /** Installed LoRAs of the engine. */
  loras: ImageModelOption[]
  /** Installed names hidden by the NSFW setting. */
  hidden: Set<string>
  value: LoraStep[]
  onChange: (next: LoraStep[]) => void
}) {
  const strengthBounds = policies.validation.loraStrength
  const experimental = policies.images.loras.experimental
  const [search, setSearch] = useRemembered(`image-inference.${id}.lora-search`)

  const byName = new Map(loras.map((option) => [option.name, option]))
  const chosenNames = new Set(loraNames(value))

  const optionsExcept = (ownName: string | null): ComboboxOption[] => {
    const available = sortLoras(model, loras).filter((option) => option.name === ownName || !chosenNames.has(option.name))
    const group = (option: ImageModelOption) => model?.familyLabel
      ? loraMatchesModel(model, option) ? `For ${model.familyLabel}` : 'Other LoRAs'
      : 'LoRAs'
    const options: ComboboxOption[] = available.map((option) => ({ value: option.name, label: option.title, group: group(option), detail: option.familyLabel ?? fileName(option.name) }))
    if (ownName && !byName.has(ownName)) options.unshift({ value: ownName, label: fileName(ownName), group: hidden.has(ownName) ? HIDDEN_BY_NSFW_REASON : 'Not installed', detail: ownName })
    return options
  }

  const firstFree = () => sortLoras(model, loras).find((candidate) => !chosenNames.has(candidate.name))?.name ?? ''

  const move = (index: number, delta: number) => {
    const target = index + delta
    if (target < 0 || target >= value.length) return
    const next = [...value]
    ;[next[index], next[target]] = [next[target]!, next[index]!]
    onChange(next)
  }

  const flat = flattenLoras(value, strengthBounds.default, (name) => pageStrength(byName.get(name), strengthBounds))
  const total = flat.reduce((sum, entry) => sum + entry.strength, 0)
  const overloaded = flat.length > 1 && total > strengthBounds.default * 1.5

  return <div className="space-y-2">
    {value.map((step, index) => step.kind === 'base'
      ? <BaseRow key={index} id={id} index={index} count={value.length} step={step} byName={byName} model={model} hidden={hidden}
          strengthBounds={strengthBounds} options={optionsExcept(step.name || null)} search={search} setSearch={setSearch}
          onMove={(delta) => move(index, delta)} onRemove={() => onChange(removeLora(value, { position: index + 1 }))}
          onRename={(name) => onChange(value.map((item, i) => i === index ? { ...item, name } : item))}
          onStrength={(strength) => onChange(setStep(value, index + 1, { strength }))} />
      : <GroupRow key={index} id={id} index={index} count={value.length} step={step} byName={byName} model={model} hidden={hidden}
          strengthBounds={strengthBounds} optionsExcept={optionsExcept} search={search} setSearch={setSearch}
          onMove={(delta) => move(index, delta)} onRemove={() => onChange(removeLora(value, { position: index + 1 }))}
          onChangeStep={(next) => onChange(value.map((item, i) => i === index ? next : item))}
          onStrength={(strength) => onChange(setStep(value, index + 1, { strength }))} />)}

    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex items-center gap-2">
        <Button type="button" size="xs" variant="outline" onClick={() => { const name = firstFree(); if (name) onChange(addBase(value, name, null)) }}>
          <Plus className="size-3" />Add base
        </Button>
        <Button type="button" size="xs" variant="outline" onClick={() => {
          const free = sortLoras(model, loras).filter((option) => !chosenNames.has(option.name)).slice(0, 2).map((option) => option.name)
          if (free.length) onChange(addGroup(value, free.map((name) => ({ name, share: 1 / free.length })), null))
        }}>
          <Plus className="size-3" />Add group
        </Button>
      </div>
      {flat.length > experimental ? <p className="text-small text-amber-700 dark:text-amber-300">More than {experimental} LoRAs is experimental: stacked LoRAs add up and tend to overcook.</p> : null}
      {flat.length
        ? <p className={overloaded ? 'text-small text-amber-700 dark:text-amber-300' : 'text-small text-muted-foreground'}>
            Total strength {Math.round(total * 100) / 100}{overloaded ? ' — stacked LoRAs add up; consider lowering some.' : ''}
          </p>
        : null}
    </div>

    {flat.length ? <EffectiveWeights flat={flat} byName={byName} /> : null}
  </div>
}

function StepControls({ index, count, onMove, onRemove }: { index: number; count: number; onMove: (delta: number) => void; onRemove: () => void }) {
  return <div className="flex shrink-0 items-center gap-0.5">
    <Button type="button" size="icon-sm" variant="ghost" aria-label="Move up" disabled={index === 0} onClick={() => onMove(-1)}><ArrowUp className="size-3" /></Button>
    <Button type="button" size="icon-sm" variant="ghost" aria-label="Move down" disabled={index === count - 1} onClick={() => onMove(1)}><ArrowDown className="size-3" /></Button>
    <Button type="button" size="icon-sm" variant="ghost" aria-label="Remove step" onClick={onRemove}><X className="size-3" /></Button>
  </div>
}

/** `stored` null follows the page (shown greyed as "page 0.7" at `page`); a number is the user's own, with a Page button back to following. */
function StrengthControl({ name, stored, page, bounds, max, onChange }: { name: string; stored: number | null; page: number; bounds: { min: number; step: number }; max: number; onChange: (next: number | null) => void }) {
  const clamp = (next: number) => Math.min(max, Math.max(bounds.min, next))
  const value = stored ?? page
  return <div className="flex items-center gap-3">
    <input type="range" aria-label={`${name} strength`} min={bounds.min} max={max} step={bounds.step} value={value}
      onChange={(event) => { const next = Number(event.target.value); if (Number.isFinite(next)) onChange(clamp(next)) }} className={stored === null ? 'min-w-0 flex-1 accent-primary opacity-50' : 'min-w-0 flex-1 accent-primary'} />
    <LoraStrengthInput name={name} min={bounds.min} max={max} value={value} onChange={onChange} className={stored === null ? 'h-7 w-20 text-muted-foreground' : 'h-7 w-20'} />
    {stored === null
      ? <span className="shrink-0 text-small text-muted-foreground" title="Follows the LoRA's page recommendation (the default when it gives none)">page {value}</span>
      : <Button type="button" size="xs" variant="ghost" aria-label={`${name} follow the page`} title="Follow the LoRA's page again" onClick={() => onChange(null)}>Page</Button>}
  </div>
}

function BaseRow({ id, index, count, step, byName, model, hidden, strengthBounds, options, search, setSearch, onMove, onRemove, onRename, onStrength }: {
  id: string; index: number; count: number; step: { kind: 'base'; name: string; strength: number | null }
  byName: Map<string, ImageModelOption>; model: ImageModelOption | null; hidden: Set<string>
  strengthBounds: { min: number; max: number; step: number; default: number }
  options: ComboboxOption[]; search: string; setSearch: (next: string) => void
  onMove: (delta: number) => void; onRemove: () => void; onRename: (name: string) => void; onStrength: (strength: number | null) => void
}) {
  const option = byName.get(step.name) ?? null
  return <div className="space-y-1.5 rounded-md border border-border px-3 py-2">
    <div className="flex items-center gap-2">
      <Combobox id={index === 0 ? `${id}-lora` : undefined} aria-label={`LoRA step ${index + 1}`} value={step.name} options={options}
        placeholder="Choose a LoRA" searchPlaceholder="Filter by name, family or file" emptyText="No LoRA matches" search={search} onSearchChange={setSearch}
        onChange={onRename} />
      <StepControls index={index} count={count} onMove={onMove} onRemove={onRemove} />
    </div>
    <StrengthControl name={`LoRA step ${index + 1}`} stored={step.strength} page={pageStrength(option ?? undefined, strengthBounds)} bounds={strengthBounds} max={strengthBounds.max} onChange={onStrength} />
    <RangeHint option={option} value={step.strength ?? pageStrength(option ?? undefined, strengthBounds)} />
    <ErrorLine variant="inline" message={step.name && hidden.has(step.name) ? `${HIDDEN_BY_NSFW_REASON}: choose another LoRA or remove this step.` : null} />
    {option && model && !loraMatchesModel(model, option) && option.familyLabel
      ? <p className="text-small text-muted-foreground">Made for {option.familyLabel}; it may behave differently on {model.familyLabel ?? 'this model'}.</p>
      : null}
    {option?.triggerWords.length ? <p className="text-small text-muted-foreground">Trigger words, added to every prompt: {option.triggerWords.join(', ')}</p> : null}
  </div>
}

function GroupRow({ id, index, count, step, byName, model, hidden, strengthBounds, optionsExcept, search, setSearch, onMove, onRemove, onChangeStep, onStrength }: {
  id: string; index: number; count: number; step: { kind: 'group'; strength: number | null; members: { name: string; share: number }[] }
  byName: Map<string, ImageModelOption>; model: ImageModelOption | null; hidden: Set<string>
  strengthBounds: { min: number; max: number; step: number; default: number }
  optionsExcept: (name: string | null) => ComboboxOption[]; search: string; setSearch: (next: string) => void
  onMove: (delta: number) => void; onRemove: () => void; onChangeStep: (next: LoraStep) => void; onStrength: (strength: number | null) => void
}) {
  const setMember = (memberIndex: number, patch: Partial<{ name: string; share: number }>) =>
    onChangeStep({ ...step, members: step.members.map((member, i) => i === memberIndex ? { ...member, ...patch } : member) })
  const addMember = () => {
    const free = optionsExcept(null).find((option) => !step.members.some((member) => member.name === option.value))
    if (!free) return
    const share = 1 / (step.members.length + 1)
    onChangeStep({ ...step, members: [...step.members.map((member) => ({ ...member, share: member.share * (1 - share) })), { name: free.value, share }] })
  }
  const removeMember = (memberIndex: number) => {
    const remaining = step.members.filter((_, i) => i !== memberIndex)
    if (remaining.length <= 1) { onChangeStep(remaining.length ? { kind: 'base', name: remaining[0]!.name, strength: step.strength } : step); return }
    const total = remaining.reduce((sum, member) => sum + member.share, 0) || 1
    onChangeStep({ ...step, members: remaining.map((member) => ({ ...member, share: member.share / total })) })
  }
  const setShares = (memberIndex: number, percent: number) => {
    const clamped = Math.min(100, Math.max(1, percent)) / 100
    const others = step.members.filter((_, i) => i !== memberIndex)
    const othersTotal = others.reduce((sum, member) => sum + member.share, 0) || 1
    const remaining = 1 - clamped
    onChangeStep({ ...step, members: step.members.map((member, i) => i === memberIndex ? { ...member, share: clamped } : { ...member, share: (member.share / othersTotal) * remaining }) })
  }

  return <div className="space-y-2 rounded-md border border-dashed border-border bg-muted/30 px-3 py-2">
    <div className="flex items-center justify-between gap-2">
      <span className="text-small font-medium text-muted-foreground">Group (shares split the strength below)</span>
      <StepControls index={index} count={count} onMove={onMove} onRemove={onRemove} />
    </div>
    {step.members.map((member, memberIndex) => {
      const option = byName.get(member.name) ?? null
      return <div key={memberIndex} className="space-y-1 rounded-md border border-border bg-background px-2 py-1.5">
        <div className="flex items-center gap-2">
          <Combobox aria-label={`Group ${index + 1} member ${memberIndex + 1}`} value={member.name} options={optionsExcept(member.name || null)}
            placeholder="Choose a LoRA" searchPlaceholder="Filter by name, family or file" emptyText="No LoRA matches" search={search} onSearchChange={setSearch}
            onChange={(name) => setMember(memberIndex, { name })} />
          <Button type="button" size="icon-sm" variant="ghost" aria-label="Remove member" onClick={() => removeMember(memberIndex)}><X className="size-3" /></Button>
        </div>
        <div className="flex items-center gap-3">
          <input type="range" aria-label={`Group ${index + 1} member ${memberIndex + 1} share`} min={1} max={100} step={1} value={Math.round(member.share * 100)}
            onChange={(event) => setShares(memberIndex, Number(event.target.value))} className="min-w-0 flex-1 accent-primary" />
          <span className="w-10 shrink-0 text-right text-small tabular-nums">{Math.round(member.share * 100)}%</span>
        </div>
        <RangeHint option={option} value={(step.strength ?? pageStrength(option ?? undefined, strengthBounds)) * member.share} />
        <ErrorLine variant="inline" message={member.name && hidden.has(member.name) ? `${HIDDEN_BY_NSFW_REASON}: choose another LoRA.` : null} />
        {option?.triggerWords.length ? <p className="text-small text-muted-foreground">Trigger words: {option.triggerWords.join(', ')}</p> : null}
      </div>
    })}
    <Button type="button" size="xs" variant="ghost" onClick={addMember}><Plus className="size-3" />Add member</Button>
    <StrengthControl name={`Group ${index + 1}`} stored={step.strength} page={pageStrength(byName.get(step.members[0]?.name ?? ''), strengthBounds)} bounds={strengthBounds} max={strengthBounds.max} onChange={onStrength} />
  </div>
}

/** The effective (flattened) weight of every LoRA in the tree, with the stack total and, past the experimental size, a warning (shown by the caller). */
function EffectiveWeights({ flat, byName }: { flat: { name: string; strength: number }[]; byName: Map<string, ImageModelOption> }) {
  return <ul className="space-y-0.5 rounded-md border border-dashed border-border px-3 py-2 text-small text-muted-foreground">
    {flat.map((entry, index) => <li key={index} className="flex items-center justify-between gap-2">
      <span className="truncate">{byName.get(entry.name)?.title ?? fileName(entry.name)}</span>
      <span className="shrink-0 tabular-nums">{Math.round(entry.strength * 100) / 100}</span>
    </li>)}
  </ul>
}
