import { useCallback, useMemo, useState } from 'react'
import { PickDialog, type PickGroup, type PickItem } from '~/components/pictures/pick-dialog'
import { Button } from '~/components/ui/button'
import { pictureUrl } from '~/lib/pictures/api'
import { type DraggedPicture, type PictureRef, pictureKey } from '~/lib/pictures/types'
import { imageImportCapability } from '~/lib/plugins/capabilities/image-import'
import { imageLibraryCapability } from '~/lib/plugins/capabilities/image-library'
import { ImageLibraryPicker } from '~/lib/plugins/capabilities/image-library-ui'
import { usePluginHost } from '~/lib/plugins/host/context'

/**
 * "Attach pictures" for an agent panel: one dialog, one group per place. A panel lists its own place's pictures (a board, a
 * session, a hero) as `places`; Image › Make and Image › Import have their own pickers (`image-library@1` and
 * `image-import@1`), so they are groups here that open those pickers, and everything picked comes back the same way, as
 * `DraggedPicture`s. A panel turns them into attachments with `pictureAttachment` (agent-chat/drag-payload.ts): the plugin's own
 * kind when a picture carries one, else the shared `{ kind: 'picture', source, ref }`.
 *
 *   <PicturePicker open={open} onOpenChange={setOpen} max={max} scratchpad="picture" onPick={(pictures) => onPick(pictures.map(pictureAttachment))}
 *     places={[{ key: 'board', label: 'This board', pictures: versions.map((version) => ({ ref: editPictureRef(version), label: version.label })) }]}
 *
 * `scratchpad` is "own" to keep Make's own attachment on its pictures (an agent whose tools read it) or "picture" to
 * attach them as plain pictures; leave it out to not offer Make. `imports` (default true) offers Image › Import.
 * `places` and `onPick` should keep their identity between renders.
 */
export type PlacePicture = { ref: PictureRef; label: string; src: string; detail?: string; attachment?: DraggedPicture['attachment'] }
export type PicturePlace = { key: string; label: string; pictures: readonly PlacePicture[] }

const IMPORTS = '~imports'
const SCRATCHPAD = '~scratchpad'
const NO_PLACES: readonly PicturePlace[] = []

export function PicturePicker({ open, onOpenChange, max = 1, title = 'Attach pictures', description, confirmLabel = 'Attach', places = NO_PLACES, loading = false, empty, imports = true, scratchpad, onPick }: {
  open: boolean
  onOpenChange(open: boolean): void
  max?: number
  title?: string
  description?: string
  confirmLabel?: string
  places?: readonly PicturePlace[]
  loading?: boolean
  /** Shown when the places have no pictures and Imports and Make are not offered. */
  empty?: string
  imports?: boolean
  scratchpad?: 'own' | 'picture'
  onPick(pictures: DraggedPicture[]): void | Promise<void>
}) {
  const host = usePluginHost()
  const importer = imports ? host.capabilities.get(imageImportCapability) : undefined
  const library = scratchpad ? host.capabilities.get(imageLibraryCapability) : undefined
  const [other, setOther] = useState<'imports' | 'scratchpad' | null>(null)

  const { items, groups, byKey } = useMemo(() => {
    const items: PickItem[] = []
    const byKey = new Map<string, DraggedPicture>()
    for (const place of places) {
      for (const picture of place.pictures) {
        const key = pictureKey(picture.ref)
        items.push({ key, src: picture.src, label: picture.label, detail: picture.detail, group: place.key })
        byKey.set(key, { ref: picture.ref, label: picture.label, thumbnailUrl: picture.src, ...picture.attachment ? { attachment: picture.attachment } : {} })
      }
    }
    const groups: PickGroup[] = places.map((place) => ({ key: place.key, label: place.label, count: place.pictures.length }))
    if (importer) groups.push({ key: IMPORTS, label: 'Imports' })
    if (library) groups.push({ key: SCRATCHPAD, label: 'Make' })
    return { items, groups, byKey }
  }, [places, importer, library])

  const pick = useCallback((keys: readonly string[]) => onPick(keys.flatMap((key) => byKey.get(key) ?? [])), [byKey, onPick])
  const picked = useCallback((pictures: DraggedPicture[]) => {
    setOther(null)
    onOpenChange(false)
    void onPick(pictures)
  }, [onPick, onOpenChange])
  const pickedLibrary = useCallback((images: { sessionId: string; imageId: string; label: string; attachment: DraggedPicture['attachment'] }[]) => picked(images.map((image) => {
    const ref: PictureRef = { source: 'scratch-image', ref: `${image.sessionId}/${image.imageId}` }
    return { ref, label: image.label, thumbnailUrl: pictureUrl(ref, 128), ...scratchpad === 'own' && image.attachment ? { attachment: image.attachment } : {} }
  })), [picked, scratchpad])
  const hint = useMemo(() => importer || library
    ? <div className="flex flex-col items-center gap-3 p-8 text-center text-small text-muted-foreground">
        <p>{places.length ? 'Nothing here. ' : ''}Choose from the pictures of another place.</p>
        <div className="flex flex-wrap justify-center gap-2">
          {importer ? <Button size="sm" variant="outline" onClick={() => setOther('imports')}>Choose from imports…</Button> : null}
          {library ? <Button size="sm" variant="outline" onClick={() => setOther('scratchpad')}>Choose from Make…</Button> : null}
        </div>
      </div>
    : empty ?? 'Nothing to attach yet.', [importer, library, places.length, empty])

  return <>
    <PickDialog open={open && other === null} onOpenChange={onOpenChange} title={title} description={description} confirmLabel={confirmLabel} max={max}
      items={items} groups={groups.length > 1 || importer || library ? groups : undefined} loading={loading} search empty={hint} onPick={pick} />
    {importer && other === 'imports' ? <importer.Picker open onOpenChange={(next) => { if (!next) setOther(null) }} onPick={picked} max={max} title="Add from imports" confirmLabel={confirmLabel} /> : null}
    {library && other === 'scratchpad' ? <ImageLibraryPicker open onOpenChange={(next) => { if (!next) setOther(null) }} onPick={pickedLibrary} max={max} title="Attach Make pictures" confirmLabel={confirmLabel} /> : null}
  </>
}
