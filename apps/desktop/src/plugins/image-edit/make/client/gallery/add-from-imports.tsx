import { FolderInput } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { usePluginHost } from '~/lib/plugins/host/context'
import { imageImportCapability } from '~/lib/plugins/capabilities/image-import'
import type { DraggedPicture } from '~/lib/pictures/types'

/**
 * "Add from imports": opens the import picker of Image › Import (`image-import@1`), the only way pictures from outside come
 * in. Hidden while no plugin provides it. `onPick` should keep its identity between renders.
 */
export function AddFromImports({ onPick, disabled, title = 'Add from imports', confirmLabel = 'Add' }: {
  onPick: (pictures: DraggedPicture[]) => void
  disabled?: boolean
  title?: string
  confirmLabel?: string
}) {
  const host = usePluginHost()
  const [open, setOpen] = useState(false)
  const imports = host.capabilities.get(imageImportCapability)
  if (!imports) return null
  return <>
    <Button size="sm" variant="outline" disabled={disabled} title="Add pictures from Image › Import" onClick={() => setOpen(true)}><FolderInput className="size-3.5" />Add from imports</Button>
    {open ? <imports.Picker open onOpenChange={setOpen} onPick={onPick} title={title} confirmLabel={confirmLabel} /> : null}
  </>
}
