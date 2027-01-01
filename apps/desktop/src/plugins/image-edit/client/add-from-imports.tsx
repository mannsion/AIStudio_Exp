import { ImagePlus } from 'lucide-react'
import { useCallback, useState } from 'react'
import { Button } from '~/components/ui/button'
import { Tip } from '~/components/ui/tooltip'
import { usePluginHost } from '~/lib/plugins/host/context'
import { imageImportCapability } from '~/lib/plugins/capabilities/image-import'
import type { DraggedPicture, PictureRef } from '~/lib/pictures/types'

/** The pictures' refs, for a server function that copies them in. */
export const refsOf = (items: readonly DraggedPicture[]): PictureRef[] => items.map((item) => item.ref)

/**
 * "Add from imports": a button that opens the Image › Import picker (`image-import@1`) and hands the chosen pictures on. It
 * is the only way pictures from outside come into Bulk and Detail (besides dragging pictures in). Nothing shows while the
 * Image plugin's picker is unavailable.
 */
export function AddFromImports({ onPick, title, max, disabled }: { onPick(pictures: DraggedPicture[]): void; title: string; max: number; disabled?: boolean }) {
  const host = usePluginHost()
  const imports = host.capabilities.get(imageImportCapability)
  const [open, setOpen] = useState(false)
  const show = useCallback(() => setOpen(true), [])
  const pick = useCallback((pictures: DraggedPicture[]) => { setOpen(false); onPick(pictures) }, [onPick])
  if (!imports) return null
  const { Picker } = imports
  return <>
    <Tip label="Add from imports"><Button size="icon-sm" variant="ghost" aria-label="Add from imports" disabled={disabled} onClick={show}><ImagePlus className="size-3.5" /></Button></Tip>
    {open ? <Picker open onOpenChange={setOpen} onPick={pick} max={max} title={title} confirmLabel="Add" /> : null}
  </>
}
