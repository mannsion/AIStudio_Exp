import { useQueryClient } from '@tanstack/react-query'
import { Check } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { useAction } from '~/lib/hooks/use-action'
import { plural } from '~/lib/format'
import { Textarea } from '~/components/ui/textarea'
import { usePolicies } from '~/lib/policies/context'
import type { ForgeDraftForm, ForgeRenderSummary, ForgeSession } from '~/plugins/model-studio/contracts/types'
import { composeSpec, draftComponents, estimateRank } from '~/plugins/model-studio/domain/forge'
import { forgeRenderUrl } from './api'
import { saveForgeLora } from './api'
import { loraColor } from './session/colors'

const list = (text: string) => text.split(',').map((item) => item.trim()).filter(Boolean)

/**
 * Save LoRA…: the manual form (the agent may only prefill it with fill_save_form). Name, description, trigger words, tags,
 * the strength to use it at and the example renders; the lineage and the license note are read-only. Save bakes the file,
 * registers it in Weightroom with its lineage, and it shows up on every shelf. Saving is the user's alone.
 */
export function SaveDialog({ sessionId, session, draftId, renders, onClose }: {
  sessionId: string; session: ForgeSession; draftId: string | null; renders: readonly ForgeRenderSummary[]; onClose: () => void
}) {
  const draft = session.drafts.find((item) => item.id === draftId)
  return <Modal open={Boolean(draft)} onOpenChange={(open) => { if (!open) onClose() }} title="Save LoRA" width="lg"
    description="Name the forged LoRA, choose its example renders and save it to the model library.">
    {draft ? <SaveForm key={draft.id} sessionId={sessionId} session={session} draftId={draft.id} initial={draft.form} previews={draft.previews} renders={renders} onClose={onClose} /> : null}
  </Modal>
}

function SaveForm({ sessionId, session, draftId, initial, previews, renders, onClose }: {
  sessionId: string; session: ForgeSession; draftId: string; initial: ForgeDraftForm; previews: string[]; renders: readonly ForgeRenderSummary[]; onClose: () => void
}) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const strength = policies.validation.loraStrength
  const [name, setName] = useState(initial.name)
  const [description, setDescription] = useState(initial.description)
  const [triggers, setTriggers] = useState(initial.triggers.join(', '))
  const [tags, setTags] = useState(initial.tags.join(', '))
  const [level, setLevel] = useState(String(initial.strength))
  const [examples, setExamples] = useState<string[]>(initial.examples)
  const { run, busy, error } = useAction()
  const [saved, setSaved] = useState<string | null>(null)
  const id = useId()
  const draft = session.drafts.find((item) => item.id === draftId)!
  const spec = useMemo(() => composeSpec(draft, session.signatures, session.rack.map((item) => ({ name: item.name, sha256: item.sha256 }))), [draft, session])
  const rank = estimateRank(spec)
  const perSource = spec.sources.map((source, index) => ({ ...source, components: spec.components.filter((item) => item.source === index).length }))
  const choices = [...previews, ...renders.filter((item) => item.status === 'complete' && !previews.includes(item.id)).map((item) => item.id)].slice(0, 24)
  const levelNumber = Number(level)
  const valid = name.trim().length > 0 && Number.isFinite(levelNumber) && levelNumber >= strength.min && levelNumber <= strength.max && draftComponents(draft, session.signatures).length > 0

  function save() {
    void run(async () => {
      const form: ForgeDraftForm = { name: name.trim(), description: description.trim(), triggers: list(triggers), tags: list(tags), strength: levelNumber, examples }
      const result = await saveForgeLora({ data: { session: sessionId, draft: draftId, form } })
      setSaved(result.record)
      for (const key of ['forge-session', 'forge-shelf', 'model-library']) void queryClient.invalidateQueries({ queryKey: [key] })
    })
  }

  return <ModalForm onSubmit={(event) => { event.preventDefault(); if (valid && !busy && !saved) save() }} onCancel={onClose} submitLabel="Save LoRA" cancelLabel={saved ? 'Close' : 'Cancel'} note={saved ? <span role="status" className="text-primary">Saved to the model library.</span> : undefined} busy={busy} disabled={!valid || Boolean(saved)} error={error}>
    <FormField size="sm" label="Name" htmlFor={`${id}-name`}><Input id={`${id}-name`} value={name} onChange={(event) => setName(event.target.value)} className="h-8" maxLength={policies.validation.nameChars} /></FormField>
    <FormField size="sm" label="Description" htmlFor={`${id}-description`}><Textarea id={`${id}-description`} value={description} onChange={(event) => setDescription(event.target.value)} rows={3} /></FormField>
    <div className="grid gap-3 sm:grid-cols-[1fr_1fr_7rem]">
      <FormField size="sm" label="Trigger words" htmlFor={`${id}-triggers`}><Input id={`${id}-triggers`} value={triggers} onChange={(event) => setTriggers(event.target.value)} placeholder="comma separated" className="h-8" /></FormField>
      <FormField size="sm" label="Tags" htmlFor={`${id}-tags`}><Input id={`${id}-tags`} value={tags} onChange={(event) => setTags(event.target.value)} placeholder="comma separated" className="h-8" /></FormField>
      <FormField size="sm" label="Strength" htmlFor={`${id}-strength`}><Input id={`${id}-strength`} type="number" step={0.05} min={strength.min} max={strength.max} value={level} onChange={(event) => setLevel(event.target.value)} className="h-8" /></FormField>
    </div>
    <FormField size="sm" label="Example renders" hint="The first one picked is the preview. A render’s recipe goes with it.">
      {choices.length ? <ul className="grid grid-cols-[repeat(auto-fill,minmax(5rem,1fr))] gap-2">
        {choices.map((choice) => <li key={choice}><button type="button" aria-pressed={examples.includes(choice)} onClick={() => setExamples((current) => current.includes(choice) ? current.filter((item) => item !== choice) : [...current, choice])}
          className={`relative block aspect-square w-full overflow-hidden rounded border bg-muted ${examples.includes(choice) ? 'border-primary ring-2 ring-primary/40' : 'border-border hover:border-primary/60'}`}>
          <img src={forgeRenderUrl(sessionId, choice, 192)} alt="" loading="lazy" className="size-full object-cover" />
          {examples.includes(choice) ? <Check className="absolute top-1 right-1 size-4 rounded-full bg-primary p-0.5 text-primary-foreground" /> : null}
        </button></li>)}
      </ul> : <EmptyState variant="inline" title="No finished renders to choose from." />}
    </FormField>
    <div className="space-y-1 rounded-md border border-border bg-muted/30 p-2 text-small" aria-label="Lineage">
      <p className="font-medium">Lineage</p>
      <ul className="space-y-0.5">{perSource.map((source) => <li key={source.sha256} className="flex items-center gap-2"><i className="size-2 rounded-full" style={{ background: loraColor(source.sha256) }} />
        <span className="flex-1 truncate">{source.name}</span><span className="text-muted-foreground tabular-nums">{plural(source.components, 'component')} · {source.sha256.slice(0, 8)}</span></li>)}</ul>
      <p className="text-[10px] text-muted-foreground">{spec.components.length} components in {rank.modules} modules, forged at rank {rank.rank}{rank.rank < rank.exact ? ` (exact: ${rank.exact})` : ''}. Weightroom registers the parents with it.</p>
    </div>
    <p className="rounded-md border border-amber-500/30 bg-amber-500/5 p-2 text-[11px] text-amber-700 dark:text-amber-300">
      License: the new LoRA takes the most restrictive license of its {perSource.length === 1 ? 'parent' : `${perSource.length} parents`} (Weightroom merges them when it registers the file). Check each parent’s license before you share or sell images made with it.</p>
  </ModalForm>
}
