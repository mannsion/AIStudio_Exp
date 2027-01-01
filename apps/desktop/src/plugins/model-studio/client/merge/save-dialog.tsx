import { useQueryClient } from '@tanstack/react-query'
import { X } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { NumberBox } from '~/components/ui/number-input'
import { Switch } from '~/components/ui/switch'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { plural } from '~/lib/format'
import { usePolicies } from '~/lib/policies/context'
import { cn } from '~/lib/utils'
import type { ComponentRecipe, MergeCandidate, MergeExperiment, MergeRecipe, MergeRender, MergeSaveForm } from '~/plugins/model-studio/contracts/merge'
import { MERGE_ARCHITECTURES } from '~/plugins/model-studio/domain/merge/architectures'
import { mergeRenderUrl, saveMergeCandidate } from './api'
import { refreshMerge } from './hooks'
import { SourceBadge } from './theme'

const MAX_PREVIEWS = 4
/** The ranks a LoRA is usually extracted at: small and fast to large and faithful. */
const RANK_PRESETS = [16, 32, 64, 128, 256]
const list = (text: string) => text.split(',').map((item) => item.trim()).filter(Boolean)

/** The source ids one component reads: a kept source, a merge's base and inputs, or every source ref of a graph's operations. */
function componentSources(component: ComponentRecipe): string[] {
  if (component.mode === 'keep') return [component.source]
  if (component.mode === 'merge') return [...(component.base ? [component.base] : []), ...component.inputs.map((input) => input.source)]
  if (component.mode === 'graph') return component.nodes.flatMap((node) => [...(node.base ? [node.base] : []), ...node.inputs.map((input) => input.ref)])
  return []
}

/** Whether a component is a merge of its own (one operation or a graph), so it can be saved as a file of its own. */
const isMerged = (component: ComponentRecipe) => component.mode === 'merge' || component.mode === 'graph'

/** The source ids a recipe reads for the model and the LoRAs, models first (their trigger words and cards come first). */
function parents(recipe: MergeRecipe, known: ReadonlySet<string>): string[] {
  const ids = [...componentSources(recipe.model), ...componentSources(recipe.textEncoder), ...componentSources(recipe.vae), ...recipe.loras.map((lora) => lora.source)]
    .filter((id) => known.has(id))
  return ids.filter((id, index) => ids.indexOf(id) === index)
}

/** The form a candidate opens with when the agent has not filled it: parents' trigger words, the anchor's family, the parts that were merged. */
function initialForm(experiment: MergeExperiment, candidate: MergeCandidate): MergeSaveForm {
  const recipe = candidate.recipe
  const used = parents(recipe, new Set(experiment.sources.map((source) => source.id))).map((id) => experiment.sources.find((source) => source.id === id)).filter((source) => source !== undefined)
  const anchor = used[0]
  return {
    candidate: candidate.id, name: `${experiment.name} ${candidate.name}`, version: /^v\d/.test(candidate.name) ? candidate.name : '', description: '',
    triggerWords: used.flatMap((source) => source.triggerWords).filter((word, index, all) => all.indexOf(word) === index), tags: [],
    baseModel: anchor?.family ?? (experiment.architecture ? MERGE_ARCHITECTURES[experiment.architecture].label : ''), nsfw: false,
    parts: {
      model: recipe.kind === 'model', textEncoder: isMerged(recipe.textEncoder), vae: isMerged(recipe.vae),
      lora: recipe.kind === 'lora' ? { rank: recipe.lora?.rank ?? 64 } : null,
    },
    previews: [], fastCopy: false,
  }
}

/**
 * Save to the library: the manual form (the agent may only prefill it with fill_save_form). Name, version, description,
 * trigger words (inherited from the parents, removable chips), tags, the base model, which parts to write (a LoRA at a rank
 * preset), example pictures from the candidate's test renders and Weightroom's fast copy. Saving merges again at full
 * precision, writes the files into Weightroom's inbox and registers them with the parents and the recipe. Saving is the
 * user's alone.
 */
export function MergeSaveDialog({ experiment, candidate, renders, onClose }: {
  experiment: MergeExperiment; candidate: MergeCandidate | null; renders: readonly MergeRender[]; onClose: () => void
}) {
  return <Modal open={Boolean(candidate)} onOpenChange={(open) => { if (!open) onClose() }} title="Save to the library" width="lg"
    description="Name the merge, choose its pictures and save it. Weightroom registers it with the models it came from.">
    {candidate ? <SaveForm key={candidate.id} experiment={experiment} candidate={candidate} renders={renders} onClose={onClose} /> : null}
  </Modal>
}

/** Rank choices as chips, with the number box for any other value. */
function RankPicker({ rank, max, disabled, onChange }: { rank: number; max: number; disabled?: boolean; onChange: (rank: number) => void }) {
  return <div className="flex flex-wrap items-center gap-1">
    {RANK_PRESETS.filter((preset) => preset <= max).map((preset) => <button key={preset} type="button" disabled={disabled} aria-pressed={rank === preset} onClick={() => onChange(preset)}
      className={cn('rounded-md border px-2 py-0.5 text-small tabular-nums transition-colors duration-150 disabled:opacity-50', rank === preset ? 'border-primary bg-primary/10 text-foreground' : 'border-border text-muted-foreground hover:border-primary/50')}>{preset}</button>)}
    <NumberBox value={rank} integer min={1} max={max} ariaLabel="Rank" className="w-20" disabled={disabled} onCommit={onChange} />
  </div>
}

function SaveForm({ experiment, candidate, renders, onClose }: { experiment: MergeExperiment; candidate: MergeCandidate; renders: readonly MergeRender[]; onClose: () => void }) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const { run, busy, error } = useAction()
  const id = useId()
  const initial = useMemo(() => experiment.saveForm?.candidate === candidate.id ? experiment.saveForm : initialForm(experiment, candidate), [experiment, candidate])
  const recipe = candidate.recipe
  const [name, setName] = useState(initial.name)
  const [version, setVersion] = useState(initial.version)
  const [description, setDescription] = useState(initial.description)
  const [triggers, setTriggers] = useState<string[]>(initial.triggerWords)
  const [triggerDraft, setTriggerDraft] = useState('')
  const [tags, setTags] = useState(initial.tags.join(', '))
  const [baseModel, setBaseModel] = useState(initial.baseModel)
  const [nsfw, setNsfw] = useState(initial.nsfw)
  const [parts, setParts] = useState(initial.parts)
  const [previews, setPreviews] = useState<string[]>(initial.previews)
  const [fastCopy, setFastCopy] = useState(initial.fastCopy)
  const [saved, setSaved] = useState<{ part: string; name: string }[] | null>(null)
  const rankMax = policies.studio.merge.loraRankMax

  const choices = useMemo(() => {
    const own = renders.filter((item) => item.status === 'complete' && item.column.kind === 'candidate' && item.column.id === candidate.id).map((item) => item.id)
    return [...initial.previews.filter((item) => !own.includes(item)), ...own].slice(0, 24)
  }, [renders, candidate.id, initial.previews])
  const known = useMemo(() => new Set(experiment.sources.map((source) => source.id)), [experiment.sources])
  const kept = experiment.sources.filter((source) => parents(recipe, known).includes(source.id))
  const merging = recipe.kind === 'lora'
  const anyPart = parts.model || parts.textEncoder || parts.vae || Boolean(parts.lora)
  const valid = name.trim().length > 0 && anyPart
  const locked = Boolean(saved)

  /** Takes the typed trigger words (comma separated) into the chips, once each. */
  function takeTriggers(text: string) {
    const words = list(text)
    if (words.length) setTriggers((current) => [...current, ...words.filter((word) => !current.includes(word))])
    setTriggerDraft('')
  }

  function save() {
    void run(async () => {
      const pending = list(triggerDraft)
      const form: MergeSaveForm = {
        candidate: candidate.id, name: name.trim(), version: version.trim(), description: description.trim(), triggerWords: [...triggers, ...pending.filter((word) => !triggers.includes(word))], tags: list(tags),
        baseModel: baseModel.trim(), nsfw, parts, previews, fastCopy,
      }
      const result = await saveMergeCandidate({ data: { id: experiment.id, form } })
      refreshMerge(queryClient)
      setSaved(result.records)
    })
  }
  const togglePart = (key: 'model' | 'textEncoder' | 'vae', on: boolean) => setParts((current) => ({ ...current, [key]: on }))
  const row = (label: string, hint: string, key: 'model' | 'textEncoder' | 'vae', enabled: boolean) => <label key={key} className={cn('flex items-start justify-between gap-3', !enabled && 'opacity-50')}>
    <span className="min-w-0"><span className="block text-small font-medium">{label}</span><span className="block text-[10px] text-muted-foreground">{hint}</span></span>
    <Switch checked={enabled && parts[key]} disabled={!enabled || locked} onCheckedChange={(on) => togglePart(key, on)} aria-label={label} />
  </label>

  return <ModalForm onSubmit={(event) => { event.preventDefault(); if (valid && !busy && !saved) save() }} onCancel={onClose} submitLabel="Save" cancelLabel={saved ? 'Close' : 'Cancel'} busy={busy} disabled={!valid || locked} error={error}
    note={saved ? <span role="status" className="text-primary">Saved {plural(saved.length, 'file')} to the library.</span> : candidate.status !== 'ready' ? 'This candidate is not ready.' : undefined}>
    <div data-merge="save" className="space-y-3">
      <div className="grid gap-3 sm:grid-cols-[1fr_8rem]">
        <FormField size="sm" label="Name" htmlFor={`${id}-name`}><Input id={`${id}-name`} value={name} onChange={(event) => setName(event.target.value)} className="h-8" maxLength={policies.validation.nameChars} disabled={locked} /></FormField>
        <FormField size="sm" label="Version" htmlFor={`${id}-version`}><Input id={`${id}-version`} value={version} onChange={(event) => setVersion(event.target.value)} className="h-8" placeholder="v1" disabled={locked} /></FormField>
      </div>
      <FormField size="sm" label="Description" htmlFor={`${id}-description`} hint="Goes on the model’s card in the library, above the lineage Weightroom adds.">
        <Textarea id={`${id}-description`} value={description} onChange={(event) => setDescription(event.target.value)} rows={3} disabled={locked} />
      </FormField>

      <FormField size="sm" label={`Trigger words (${triggers.length})`} htmlFor={`${id}-triggers`} hint="Filled from the models and LoRAs it was made from. Remove any that do not belong; Enter or comma adds one.">
        <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-input bg-background p-1.5">
          {triggers.map((word) => <span key={word} className="inline-flex items-center gap-1 rounded-full bg-primary/10 py-0.5 pr-1 pl-2 text-small">
            {word}
            <button type="button" aria-label={`Remove ${word}`} disabled={locked} onClick={() => setTriggers((current) => current.filter((item) => item !== word))} className="grid size-4 place-items-center rounded-full text-muted-foreground hover:bg-primary/20 hover:text-foreground disabled:opacity-50"><X className="size-3" /></button>
          </span>)}
          <input id={`${id}-triggers`} value={triggerDraft} disabled={locked} placeholder={triggers.length ? 'add…' : 'add a trigger word'}
            onChange={(event) => { const text = event.target.value; if (text.includes(',')) takeTriggers(text); else setTriggerDraft(text) }}
            onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); takeTriggers(triggerDraft) } else if (event.key === 'Backspace' && !triggerDraft && triggers.length) setTriggers((current) => current.slice(0, -1)) }}
            onBlur={() => takeTriggers(triggerDraft)}
            className="h-6 min-w-24 flex-1 bg-transparent text-small outline-none placeholder:text-muted-foreground" />
        </div>
      </FormField>

      <div className="grid gap-3 sm:grid-cols-2">
        <FormField size="sm" label="Tags" htmlFor={`${id}-tags`}><Input id={`${id}-tags`} value={tags} onChange={(event) => setTags(event.target.value)} placeholder="comma separated" className="h-8" disabled={locked} /></FormField>
        <div className="grid grid-cols-[1fr_auto] items-end gap-3">
          <FormField size="sm" label="Base model" htmlFor={`${id}-base`}><Input id={`${id}-base`} value={baseModel} onChange={(event) => setBaseModel(event.target.value)} className="h-8" disabled={locked} /></FormField>
          <label className="flex items-center gap-2 pb-1 text-small"><Switch checked={nsfw} disabled={locked} onCheckedChange={setNsfw} aria-label="Adult content" />Adult</label>
        </div>
      </div>

      <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3">
        <p className="text-small font-medium">What to save</p>
        {merging
          ? <div className="space-y-1.5">
            <div><span className="block text-small font-medium">The merged LoRA</span><span className="block text-[10px] text-muted-foreground">A new LoRA file, made at the rank below. Higher keeps more of the merge and makes a larger file.</span></div>
            <RankPicker rank={parts.lora?.rank ?? 64} max={rankMax} disabled={locked} onChange={(rank) => setParts((current) => ({ ...current, lora: { rank } }))} />
          </div>
          : <>
            {row('Model', 'The merged diffusion model or checkpoint.', 'model', true)}
            {row('Text encoder', isMerged(recipe.textEncoder) ? 'The merged text encoder, as its own file.' : 'Not merged in this recipe.', 'textEncoder', isMerged(recipe.textEncoder))}
            {row('VAE', isMerged(recipe.vae) ? 'The merged VAE, as its own file.' : 'Not merged in this recipe.', 'vae', isMerged(recipe.vae))}
            <div className="space-y-1.5">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0 flex-1"><span className="block text-small font-medium">Also extract a LoRA</span><span className="block text-[10px] text-muted-foreground">The difference from the base model, compressed to a rank. Handy to apply the merge to another model.</span></div>
                <Switch checked={Boolean(parts.lora)} disabled={locked} onCheckedChange={(on) => setParts((current) => ({ ...current, lora: on ? { rank: 64 } : null }))} aria-label="Extract a LoRA" />
              </div>
              {parts.lora ? <RankPicker rank={parts.lora.rank} max={rankMax} disabled={locked} onChange={(rank) => setParts((current) => ({ ...current, lora: { rank } }))} /> : null}
            </div>
          </>}
        <label className="flex items-start justify-between gap-3">
          <span className="min-w-0"><span className="block text-small font-medium">Fast copy</span><span className="block text-[10px] text-muted-foreground">Ask Weightroom for its quantized INT8 copy once saved, where it has a recipe for this family. Faster to load and half the size.</span></span>
          <Switch checked={fastCopy} disabled={locked} onCheckedChange={setFastCopy} aria-label="Fast copy" />
        </label>
      </div>

      <FormField size="sm" label={`Example pictures (${previews.length}/${MAX_PREVIEWS})`} hint="The first one picked is the preview. A render’s prompt and settings go with it.">
        {choices.length
          ? <ul className="grid grid-cols-[repeat(auto-fill,minmax(5.5rem,1fr))] gap-2">
            {choices.map((choice) => {
              const at = previews.indexOf(choice)
              const on = at >= 0
              return <li key={choice}><button type="button" aria-pressed={on} disabled={locked || (!on && previews.length >= MAX_PREVIEWS)}
                onClick={() => setPreviews((current) => current.includes(choice) ? current.filter((item) => item !== choice) : [...current, choice])}
                className={cn('relative block aspect-square w-full overflow-hidden rounded-md border bg-muted transition-[border-color,box-shadow] duration-150 disabled:opacity-40', on ? 'border-primary ring-2 ring-primary/40' : 'border-border hover:border-primary/60')}>
                <img src={mergeRenderUrl(experiment.id, choice, 192)} alt="" loading="lazy" className="size-full object-cover" />
                {on ? <span className="absolute top-1 right-1 grid size-5 place-items-center rounded-full bg-primary text-[11px] font-medium text-primary-foreground tabular-nums">{at + 1}</span> : null}
              </button></li>
            })}
          </ul>
          : <EmptyState variant="inline" title="No finished test renders of this candidate yet." />}
      </FormField>

      <div className="space-y-1.5 rounded-md border border-border bg-muted/30 p-2 text-small" aria-label="Lineage">
        <p className="font-medium">Lineage</p>
        <ul className="space-y-1">{kept.map((source) => <li key={source.id} className="flex items-center gap-2">
          <SourceBadge id={source.id} size="sm" /><span className="flex-1 truncate">{source.name}{source.version ? ` · ${source.version}` : ''}</span>
          <span className="shrink-0 text-muted-foreground">{source.feeds === 'lora' ? 'LoRA' : source.feeds === 'model' ? 'model' : source.feeds.replace('_', ' ')}</span>
        </li>)}</ul>
        <p className="text-[10px] text-muted-foreground">Weightroom records the method, the weights and these parents with the file, and gives the card its parents’ cards. Saving merges again at {recipe.output.dtype}{candidate.report?.kept === false ? ' (the candidate was too large to keep in RAM)' : ''}.</p>
      </div>
      <p className="rounded-md border border-amber-500/30 bg-amber-500/5 p-2 text-[11px] text-amber-700 dark:text-amber-300">
        License: the merge takes the most restrictive license of its {plural(kept.length, 'parent')}. Check each parent’s license before you share or sell images made with it.</p>
    </div>
  </ModalForm>
}
