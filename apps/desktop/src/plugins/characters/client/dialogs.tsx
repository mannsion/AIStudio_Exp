import { useQueryClient } from '@tanstack/react-query'
import { PersonStanding, Trash2 } from 'lucide-react'
import { type FormEvent, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { useEngines } from '~/lib/catalog/context'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginHost } from '~/lib/plugins/host/context'
import { STAGE_LABELS, type StageId } from '../contracts/types'
import { charactersApi } from './api'
import { characterPage, CHARACTERS_HOME } from './paths'

/** A new character's standing height when the brief names none. */
export const DEFAULT_HEIGHT_CM = 170

/** The installed image engines a design can be drawn on, by their catalog names; '' is the workspace's default. */
export function useImageEngines(): { id: string; label: string }[] {
  const engines = useEngines()
  return useMemo(() => engines.image.map((engine) => ({ id: engine.id, label: engine.label })), [engines])
}

export function EngineSelect({ id, value, onChange }: { id?: string; value: string; onChange: (value: string) => void }) {
  const engines = useImageEngines()
  const known = !value || engines.some((engine) => engine.id === value)
  return <Select id={id} value={value} onChange={(event) => onChange(event.target.value)} className="h-8 text-small">
    <option value="">The workspace's default</option>
    {engines.map((engine) => <option key={engine.id} value={engine.id}>{engine.label}</option>)}
    {known ? null : <option value={value}>{value} (not installed)</option>}
  </Select>
}

/** New character: its name and brief. It opens in the studio, where Run all starts it. */
export function NewCharacterDialog({ onClose }: { onClose: () => void }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const action = useAction()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [heightCm, setHeightCm] = useState(DEFAULT_HEIGHT_CM)
  const [style, setStyle] = useState('')
  const [engine, setEngine] = useState('')
  const submit = (event: FormEvent) => {
    event.preventDefault()
    void action.run(async () => {
      const made = await charactersApi.create({ name: name.trim(), brief: { description: description.trim(), heightCm, style: style.trim(), engine, adult: true, plan: 'human' } })
      await queryClient.invalidateQueries({ queryKey: ['characters', 'list'] })
      onClose()
      await host.navigation.open(characterPage(made.id))
    })
  }
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title="New character" icon={PersonStanding} width="lg"
    description="Every character is an adult. The description is what the design is drawn from; you can change it later.">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Create" busy={action.busy} error={action.error} disabled={!name.trim()}>
      <FormField size="sm" label="Name" htmlFor="character-name">
        <Input id="character-name" value={name} maxLength={120} onChange={(event) => setName(event.target.value)} placeholder="Yuki" />
      </FormField>
      <FormField size="sm" label="Description" htmlFor="character-description" hint="Body, face, skin, hair: what the character looks like. Clothes are made separately.">
        <Textarea id="character-description" rows={5} value={description} maxLength={8000} onChange={(event) => setDescription(event.target.value)}
          placeholder="A slim woman in her twenties with a short black bob, pale skin and a round face" />
      </FormField>
      <div className="grid grid-cols-3 gap-3">
        <FormField size="sm" label="Height" htmlFor="character-height">
          <NumberBox id="character-height" value={heightCm} min={30} max={400} integer unit="cm" ariaLabel="Height in centimetres" onCommit={setHeightCm} />
        </FormField>
        <FormField size="sm" label="Style" htmlFor="character-style" hint="Anime, realistic, clay…">
          <Input id="character-style" value={style} maxLength={400} onChange={(event) => setStyle(event.target.value)} placeholder="anime" />
        </FormField>
        <FormField size="sm" label="Image engine" htmlFor="character-engine" hint="Draws the design and the views">
          <EngineSelect id="character-engine" value={engine} onChange={setEngine} />
        </FormField>
      </div>
    </ModalForm>
  </Modal>
}

export function RenameCharacterDialog({ id, name, onClose }: { id: string; name: string; onClose: () => void }) {
  const queryClient = useQueryClient()
  const action = useAction()
  const [draft, setDraft] = useState(name)
  const submit = (event: FormEvent) => {
    event.preventDefault()
    void action.run(async () => {
      await charactersApi.rename(id, draft.trim())
      await queryClient.invalidateQueries({ queryKey: ['characters'] })
      onClose()
    })
  }
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title="Rename character" width="sm">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Rename" busy={action.busy} error={action.error} disabled={!draft.trim() || draft.trim() === name}>
      <FormField size="sm" label="Name" htmlFor="character-rename">
        <Input id="character-rename" value={draft} maxLength={120} onChange={(event) => setDraft(event.target.value)} />
      </FormField>
    </ModalForm>
  </Modal>
}

/** Deletes a character after saying what goes with it; its work is stopped first (the server does that). */
export function DeleteCharacterDialog({ id, name, onClose }: { id: string; name: string; onClose: () => void }) {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const action = useAction()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    void action.run(async () => {
      await charactersApi.remove(id)
      const page = characterPage(id)
      if (host.snapshot().location.pathname === page) await host.navigation.open(CHARACTERS_HOME)
      host.tabs.closeUnder(page)
      queryClient.removeQueries({ queryKey: ['characters', 'character', id] })
      queryClient.removeQueries({ queryKey: ['characters', 'live', id] })
      await queryClient.invalidateQueries({ queryKey: ['characters', 'list'] })
      onClose()
    })
  }
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title={`Delete ${name}?`} icon={Trash2} width="sm">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Delete" tone="destructive" busy={action.busy} error={action.error}>
      <p className="text-small">This deletes the character and every picture, mesh and run of it. Work it is doing now is stopped first. It cannot be undone.</p>
    </ModalForm>
  </Modal>
}

/** Deletes one run and its files. */
export function DeleteRunDialog({ characterId, stage, runId, label, onClose }: { characterId: string; stage: StageId; runId: string; label: string; onClose: () => void }) {
  const queryClient = useQueryClient()
  const action = useAction()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    void action.run(async () => {
      const next = await charactersApi.removeRun(characterId, stage, runId)
      queryClient.setQueryData(['characters', 'character', characterId], next)
      onClose()
    })
  }
  return <Modal open onOpenChange={(open) => { if (!open) onClose() }} title="Delete this run?" icon={Trash2} width="sm">
    <ModalForm onSubmit={submit} onCancel={onClose} submitLabel="Delete" tone="destructive" busy={action.busy} error={action.error}>
      <p className="text-small">This deletes the {STAGE_LABELS[stage].toLowerCase()} run from {label} and every file it made. It cannot be undone.</p>
    </ModalForm>
  </Modal>
}
