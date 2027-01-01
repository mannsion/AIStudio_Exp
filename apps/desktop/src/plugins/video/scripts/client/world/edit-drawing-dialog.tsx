import { useState, type FormEvent } from 'react'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Textarea } from '~/components/ui/textarea'
import { useScripts } from '../state/hooks'

/** Asks what to change in a drawing ("make the coat green", "show her smiling") and sends it as an edit of that drawing. */
export function EditDrawingDialog({ open, onOpenChange, itemId, title }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  itemId: string
  title: string
}) {
  const { actions } = useScripts()
  const [instruction, setInstruction] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent) {
    event.preventDefault()
    const text = instruction.trim()
    if (!text) return
    setBusy(true)
    await actions.editDrawing({ item: itemId, instruction: text })
    setBusy(false)
    setInstruction('')
    onOpenChange(false)
  }

  return <Modal open={open} onOpenChange={onOpenChange} title={`Edit ${title}`} width="sm">
    <ModalForm onSubmit={submit} onCancel={() => onOpenChange(false)} submitLabel="Edit drawing" busy={busy} disabled={!instruction.trim()}
      note="The drawing is changed as described; the shots use the new one at once.">
      <Textarea autoFocus aria-label="What to change" placeholder="What should change? For example: make the coat dark green." value={instruction} onChange={(event) => setInstruction(event.target.value)} />
    </ModalForm>
  </Modal>
}
