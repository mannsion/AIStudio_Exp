import { useMutation } from '@tanstack/react-query'
import { useState } from 'react'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Segmented } from '~/components/ui/segmented'
import { errorMessage } from '~/lib/format'
import type { PictureSetup, SetupFieldGroup, SetupFieldId, SetupLevel, SetupLevelRef } from '~/lib/picture-setup'
import { PictureSetupEditor, type PictureSetupPinned, SetupDismissContext, type SetupSizeChoices } from './picture-setup-editor'

/** A place this setup can be edited at instead (a session, a character, a folder): its label is the scope's name on the picker. */
export type PictureSetupScope = { ref: SetupLevelRef; label: string }

export type PictureSetupFormProps = {
  levels: readonly SetupLevel[]
  here: SetupLevelRef
  value: PictureSetup | null
  /** Stores this level's own part (null when nothing is set here); the form closes once it resolves. */
  onSave(next: PictureSetup | null): Promise<void>
  pinned?: PictureSetupPinned
  groups?: readonly SetupFieldGroup[]
  hide?: readonly SetupFieldId[]
  scopes?: PictureSetupScope[]
  onScope?(ref: SetupLevelRef): void
  sizeChoices?: SetupSizeChoices
}

const keyOf = (ref: Pick<SetupLevelRef, 'kind' | 'id'>) => `${ref.kind}:${ref.id}`

/**
 * The draft of one level's setup: the editor, a scope picker when `scopes` is given (it switches the level edited through
 * `onScope`), and Save / Cancel. Save stores the draft; a failure stays on the form. Used by PictureSetupDialog and by the
 * /config dialog's source mode.
 */
export function PictureSetupForm({ levels, here, value, onSave, onClose, pinned, groups, hide, scopes, onScope, sizeChoices }: PictureSetupFormProps & { onClose: () => void }) {
  const [draft, setDraft] = useState<PictureSetup | null>(value)
  const save = useMutation({ mutationFn: () => onSave(draft), onSuccess: () => onClose() })
  return <ModalForm onSubmit={(event) => { event.preventDefault(); save.mutate() }} onCancel={onClose} submitLabel="Save" busy={save.isPending}
    error={save.isError ? errorMessage(save.error) : null}>
    {scopes && onScope
      ? <Segmented label="Scope" value={keyOf(here)} options={scopes.map((scope) => ({ value: keyOf(scope.ref), label: scope.label }))}
          onChange={(next) => { const found = scopes.find((scope) => keyOf(scope.ref) === next); if (found) onScope(found.ref) }} />
      : null}
    <SetupDismissContext.Provider value={onClose}>
      <PictureSetupEditor levels={levels} here={here} value={draft} onChange={setDraft} pinned={pinned} groups={groups} hide={hide} disabled={save.isPending} sizeChoices={sizeChoices} />
    </SetupDismissContext.Provider>
  </ModalForm>
}

export type PictureSetupDialogProps = PictureSetupFormProps & {
  open: boolean
  onOpenChange(open: boolean): void
  title: string
  description?: string
}

/**
 * The picture setup of one place in a dialog (/config and the like): a draft of the level, edited with PictureSetupEditor. The
 * form is keyed by the level, so a scope switch starts its own draft; closing without Save drops the changes.
 */
export function PictureSetupDialog({ open, onOpenChange, title, description, ...form }: PictureSetupDialogProps) {
  return <Modal open={open} onOpenChange={onOpenChange} title={title} description={description} width="xl" height="44rem" bodyClassName="flex flex-col overflow-hidden">
    <PictureSetupForm key={keyOf(form.here)} {...form} onClose={() => onOpenChange(false)} />
  </Modal>
}
