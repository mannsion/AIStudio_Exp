import { type ReactNode } from 'react'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { useAction } from '~/lib/hooks/use-action'

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  destructive = false,
  onConfirm,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  description?: ReactNode
  confirmLabel?: string
  cancelLabel?: string
  destructive?: boolean
  /** A returned promise keeps the dialog open (buttons disabled) until it settles; a failure is shown in it. */
  onConfirm: () => void | Promise<unknown>
}) {
  const { run, busy, error, clear } = useAction()
  function change(next: boolean) {
    if (busy) return
    clear()
    onOpenChange(next)
  }
  async function confirm() {
    const result = onConfirm()
    if (!(result instanceof Promise)) return change(false)
    const done = await run(async () => { await result; return true })
    if (done) onOpenChange(false)
  }
  return (
    <Modal
      open={open}
      onOpenChange={change}
      title={title}
      description={description}
      width="sm"
      footer={<>
        <Button variant="outline" size="sm" disabled={busy} onClick={() => change(false)}>{cancelLabel}</Button>
        <Button variant={destructive ? 'destructive' : 'default'} size="sm" disabled={busy} onClick={() => void confirm()}>{confirmLabel}</Button>
      </>}
    >
      {error ? <p role="alert" className="text-ui text-destructive">{error}</p> : null}
    </Modal>
  )
}
