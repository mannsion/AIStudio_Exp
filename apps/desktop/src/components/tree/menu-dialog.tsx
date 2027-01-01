import { TriangleAlert } from 'lucide-react'
import { type ReactNode, useCallback, useMemo, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { errorMessage } from '~/lib/format'

/**
 * The dialog a tree menu item opens (a confirmation, a name), one at a time: `show(render)` opens it and `dialog` draws it, in
 * the plugin's own tree contribution. `render(close)` gets the function that closes it.
 *   const menu = useMenuDialog()
 *   { label: 'Delete session', icon: Trash2, destructive: true, onSelect: () => menu.show((close) => <DeleteSessionDialog sessionId={id} onClose={close} />) }
 *   return <>{menu.dialog}</>
 */
export function useMenuDialog() {
  const [render, setRender] = useState<((close: () => void) => ReactNode) | null>(null)
  const close = useCallback(() => setRender(null), [])
  const show = useCallback((next: (close: () => void) => ReactNode) => setRender(() => next), [])
  const dialog = useMemo(() => render ? render(close) : null, [render, close])
  return { show, dialog }
}

/** `onOpenChange` for a dialog shown by `useMenuDialog`: closing it closes the slot. */
export const closedBy = (close: () => void) => (open: boolean) => { if (!open) close() }

/**
 * Runs a tree action that takes effect at once (a delete with no confirmation). A failure opens in the tree's own dialog slot,
 * so an action from a right-click can never fail silently.
 */
export function useImmediateAction(show: (render: (close: () => void) => ReactNode) => void) {
  return useCallback((action: () => Promise<unknown>) => {
    void action().catch((error: unknown) => {
      show((close) => <Modal open onOpenChange={(open) => { if (!open) close() }} icon={TriangleAlert} title="That did not work" width="sm"
        footer={<Button size="sm" onClick={close}>Close</Button>}>
        <ErrorLine variant="inline" message={errorMessage(error)} />
      </Modal>)
    })
  }, [show])
}
