import { type FormEvent, useId, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Textarea } from '~/components/ui/textarea'
import { useAction } from '~/lib/hooks/use-action'
import { usePolicies } from '~/lib/policies/context'

/**
 * The folder dialogs every library shares. The caller passes the async work (create or save, refresh the lists, open the
 * new page) and the words; the dialog closes when the work resolves and shows its failure otherwise.
 *
 * Replaces `NewFolderDialog`/`RenameFolderDialog` in image-edit/make/client/library/folder-dialogs.tsx (with a description:
 * `describe`) and model-studio/client/library/dialogs.tsx (name only), with their `LibraryDialog`/`StudioDialog` frames.
 * Folder deletion stays a `ConfirmDialog` at the caller.
 */

export interface FolderValues {
  name: string
  /** Trimmed; empty when the dialog has no description field. */
  description: string
}

/** The description field: `true` for the defaults, or its words. Leave it out for a name-only dialog. */
export type FolderDescribe = true | { label?: string; placeholder?: string }

interface FolderDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  /** The dialog's one-line explanation. */
  intro: string
  describe?: FolderDescribe
  submitLabel?: string
}

function FolderForm({ initial, placeholder, describe, submitLabel, onSubmit, onDone, where }: {
  initial: FolderValues
  placeholder?: string
  describe?: FolderDescribe
  submitLabel: string
  onSubmit: (values: FolderValues) => Promise<unknown>
  onDone: () => void
  where?: string
}) {
  const policies = usePolicies()
  const { run, busy, error } = useAction()
  const [name, setName] = useState(initial.name)
  const [description, setDescription] = useState(initial.description)
  const nameId = useId()
  const descriptionId = useId()
  const words = describe === undefined ? null : describe === true ? {} : describe

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => {
      await onSubmit({ name: name.trim(), description: words ? description.trim() : '' })
      onDone()
    })
  }

  return <ModalForm onSubmit={submit} onCancel={onDone} submitLabel={submitLabel} busy={busy} disabled={!name.trim()} error={error}>
    {where ? <p className="text-small text-muted-foreground">In {where}</p> : null}
    <FormField size="sm" label="Name" htmlFor={nameId}>
      <Input id={nameId} autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder={placeholder} />
    </FormField>
    {words ? <FormField size="sm" label={words.label ?? 'Description'} htmlFor={descriptionId}>
      <Textarea id={descriptionId} rows={3} value={description} maxLength={policies.validation.descriptionChars} onChange={(event) => setDescription(event.target.value)} placeholder={words.placeholder} />
    </FormField> : null}
  </ModalForm>
}

/** Makes a folder (or a subfolder). `create` does the work, including opening the new folder's page. */
export function NewFolderDialog({ open, onOpenChange, title, intro, describe, submitLabel = 'Create folder', namePlaceholder, where, create }: FolderDialogProps & {
  namePlaceholder?: string
  /** "Line › Folder": where it will be made, shown above the name. */
  where?: string
  create: (values: FolderValues) => Promise<unknown>
}) {
  return <Modal open={open} onOpenChange={onOpenChange} title={title} description={intro}>
    <FolderForm initial={{ name: '', description: '' }} placeholder={namePlaceholder} describe={describe} submitLabel={submitLabel} where={where} onSubmit={create} onDone={() => onOpenChange(false)} />
  </Modal>
}

/** Edits a folder's name (and description). `save` does the work, including refreshing the lists. */
export function RenameFolderDialog({ open, onOpenChange, title, intro, describe, submitLabel = 'Save', folder, save }: FolderDialogProps & {
  folder: { name: string; description?: string }
  save: (values: FolderValues) => Promise<unknown>
}) {
  return <Modal open={open} onOpenChange={onOpenChange} title={title} description={intro}>
    <FolderForm initial={{ name: folder.name, description: folder.description ?? '' }} describe={describe} submitLabel={submitLabel} onSubmit={save} onDone={() => onOpenChange(false)} />
  </Modal>
}
