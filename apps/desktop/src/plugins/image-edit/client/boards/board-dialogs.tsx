import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type FormEvent, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { ToggleChip } from '~/components/ui/badge'
import { useAction } from '~/lib/hooks/use-action'
import { plural } from '~/lib/format'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { usePolicies } from '~/lib/policies/context'
import { createEditBoard, deleteEditBoard, editBoardsQuery, runEditWork } from '~/plugins/image-edit/client/api'
import { BULK_HOME, boardPage } from '~/plugins/image-edit/contracts/paths'
import type { EditRequest, EditThen, ResizeFit } from '~/plugins/image-edit/contracts/types'

function NewBoardForm({ onDone, onCreated }: { onDone: () => void; onCreated?: (boardId: string) => void }) {
  const policies = usePolicies()
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const { busy, error, run } = useAction()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => {
      const board = await createEditBoard({ data: { name: name.trim(), ...(description.trim() ? { description: description.trim() } : {}) } })
      void queryClient.invalidateQueries({ queryKey: ['edit-boards'] })
      if (onCreated) onCreated(board.id)
      else await host.navigation.open(boardPage(board.id))
      onDone()
    })
  }
  return <ModalForm onSubmit={submit} onCancel={onDone} submitLabel="Create board" busy={busy} disabled={!name.trim()} error={error}>
    <FormField size="sm" label="Name"><Input aria-label="Name" autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="e.g. Product photos" /></FormField>
    <FormField size="sm" label="What it is for">
      <Textarea aria-label="What it is for" rows={3} value={description} maxLength={policies.validation.descriptionChars} onChange={(event) => setDescription(event.target.value)} placeholder="Optional: the edit agent reads this, e.g. photos of shoes on white, keep the shoe unchanged." />
    </FormField>
  </ModalForm>
}

/** Creates a board and opens it. */
export function NewBoardDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  return <Modal open={open} onOpenChange={onOpenChange} title="New board" description="A board holds pictures and everything done to them, and has its own edit agent.">
    <NewBoardForm onDone={() => onOpenChange(false)} />
  </Modal>
}

/** Confirms and permanently deletes a board (its pictures, history and agent chat); its work stops first. */
export function DeleteBoardDialog({ boardId, onClose }: { boardId: string | null; onClose: () => void }) {
  const boards = useQuery(editBoardsQuery)
  const queryClient = useQueryClient()
  const host = usePluginHost()
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const board = boards.data?.find((item) => item.id === boardId)

  async function remove(id: string) {
    await deleteEditBoard({ data: { boardId: id } })
    const page = boardPage(id)
    if (pathname === page) await host.navigation.open(BULK_HOME)
    host.tabs.closeUnder(page)
    for (const key of [['edit-board', id], ['edit-stack', id]]) queryClient.removeQueries({ queryKey: key })
    await queryClient.invalidateQueries({ queryKey: ['edit-boards'] })
  }

  return <ConfirmDialog
    open={Boolean(boardId)}
    onOpenChange={(open) => { if (!open) onClose() }}
    destructive
    title={`Delete ${board?.name ?? 'this board'}?`}
    description={<>
      Permanently deletes its {board ? `${plural(board.stacks, 'picture')}` : 'pictures'}, every version and the agent chat.{board?.queued ? ' Work in progress is stopped.' : ''}
      <span className="mt-2 block font-medium text-foreground">There is no trash. This can't be undone.</span>
    </>}
    confirmLabel="Delete forever"
    onConfirm={() => boardId ? remove(boardId) : undefined}
  />
}

export const THEN_CHOICES: { value: EditThen; label: string }[] = [
  { value: 'none', label: 'Keep it as another version' },
  { value: 'pick', label: 'Show it as the picture' },
  { value: 'original', label: 'Make it the original' },
  { value: 'replace', label: 'Replace the original (deletes it)' },
]

/** An enhancement is kept apart as an improved version, or becomes the picture's original: it is never picked. */
export const ENHANCE_THEN_CHOICES: { value: EditThen; label: string }[] = [
  { value: 'none', label: 'Keep it as an improved version' },
  { value: 'original', label: 'Make it the original' },
  { value: 'replace', label: 'Replace the original (deletes it)' },
]

export function ThenSelect({ value, onChange, disabled, choices = THEN_CHOICES }: { value: EditThen; onChange: (value: EditThen) => void; disabled?: boolean; choices?: { value: EditThen; label: string }[] }) {
  return <Select aria-label="When it is done" value={value} disabled={disabled} onChange={(event) => onChange(event.target.value as EditThen)}>
    {choices.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
  </Select>
}

export const FIT_CHOICES: { value: ResizeFit; label: string }[] = [
  { value: 'contain', label: 'Fit inside (keeps the shape)' },
  { value: 'crop', label: 'Fill and crop the middle' },
  { value: 'stretch', label: 'Stretch to the size' },
]

const ENHANCE_PRESETS = ['2x', '2048', '4096']

/** Enhance or resize the selected pictures: one new version each, from each one's picture, queued at once. */
export function BatchDialog({ kind, open, onOpenChange, boardId, stackIds, onDone }: {
  kind: 'enhance' | 'resize'; open: boolean; onOpenChange: (open: boolean) => void; boardId: string; stackIds: readonly string[]; onDone?: () => void
}) {
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const { busy, error, run } = useAction()
  const enhance = kind === 'enhance'
  const [size, setSize] = useState(enhance ? '2x' : '1024')
  const [fit, setFit] = useState<ResizeFit>('contain')
  const [strength, setStrength] = useState(policies.edit.enhance.strength)
  const [upscaler, setUpscaler] = useState<'photo' | 'art' | 'kandinsky'>('photo')
  const [then, setThen] = useState<EditThen>('none')
  const count = stackIds.length

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!size.trim() || !count) return
    void run(async () => {
      const request: EditRequest = enhance ? { operation: 'enhance', size: size.trim(), fit, strength, upscaler } : { operation: 'resize', size: size.trim(), fit }
      await runEditWork({ data: { boardId, work: stackIds.map((stackId) => ({ stackId, request, then })) } })
      void queryClient.invalidateQueries({ queryKey: ['edit-board', boardId] })
      onDone?.()
      onOpenChange(false)
    })
  }

  const noun = plural(count, 'picture')
  return <Modal open={open} onOpenChange={onOpenChange} title={enhance ? `Enhance ${noun}` : `Resize ${noun}`}
    description={enhance ? 'A model upscaler brings each picture to the size, then a light redraw restores fine detail. Each result is an improved version: not editable, and removed when its picture is edited again, unless it becomes the original.' : 'Plain scaling, no model. Each result is a new version.'}>
    <ModalForm onSubmit={submit} onCancel={() => onOpenChange(false)} submitLabel={enhance ? 'Enhance' : 'Resize'} busy={busy} disabled={!size.trim() || !count} error={error}>
      <FormField size="sm" label="Size" hint={enhance ? undefined : 'A box (1024x1024), a scale (0.5x) or the longest side (1536).'}>
        <div className="flex gap-2">
          <Input aria-label="Size" value={size} maxLength={32} onChange={(event) => setSize(event.target.value)} placeholder="2048x2048, 2x or 4096" />
        </div>
        {enhance ? <div className="flex gap-1.5 pt-1">
          {ENHANCE_PRESETS.map((preset) => <ToggleChip key={preset} active={size === preset} onClick={() => setSize(preset)}>{preset === '2x' ? '2x' : `${preset} long side`}</ToggleChip>)}
        </div> : null}
      </FormField>
      <FormField size="sm" label="When the shape is different">
        <Select aria-label="Fit" value={fit} onChange={(event) => setFit(event.target.value as ResizeFit)}>
          {FIT_CHOICES.map((item) => <option key={item.value} value={item.value}>{item.label}</option>)}
        </Select>
      </FormField>
      {enhance ? <FormField size="sm" label="Upscaler">
        <Select aria-label="Upscaler" value={upscaler} onChange={(event) => setUpscaler(event.target.value as 'photo' | 'art' | 'kandinsky')}>
          <option value="photo">Photo (photographs, phone and web pictures)</option>
          <option value="art">Art and renders (illustrations, anime, AI renders)</option>
          <option value="kandinsky">Kandinsky ImageSR 2.0 (diffusion super-resolution)</option>
        </Select>
      </FormField> : null}
      {enhance ? <FormField size="sm" label={upscaler === 'kandinsky' ? `Creativity · ${Math.round(strength * 8)}/8` : `Redraw strength · ${strength.toFixed(2)}`} hint={upscaler === 'kandinsky' ? 'Higher creativity synthesizes sharper micro-detail during diffusion super-resolution.' : '0 is the upscale alone; higher redraws more detail and may change the picture.'}>
        <input aria-label={upscaler === 'kandinsky' ? 'Creativity' : 'Redraw strength'} type="range" min={0} max={upscaler === 'kandinsky' ? 1 : 0.6} step={upscaler === 'kandinsky' ? 0.125 : 0.05} value={upscaler === 'kandinsky' ? strength : Math.min(strength, 0.6)} onChange={(event) => setStrength(Number(event.target.value))} className="w-full accent-primary" />
      </FormField> : null}
      <FormField size="sm" label="When it is done"><ThenSelect value={then} onChange={setThen} choices={enhance ? ENHANCE_THEN_CHOICES : THEN_CHOICES} /></FormField>
    </ModalForm>
  </Modal>
}
