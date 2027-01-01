import { useQuery } from '@tanstack/react-query'
import { Download, ImageUp } from 'lucide-react'
import { useCallback, useEffect, useMemo, useSyncExternalStore } from 'react'
import { openPictureWindow, PictureViewer } from '~/components/pictures/viewer'
import { Button } from '~/components/ui/button'
import { imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { pictureMetadataQuery, pictureUrl } from '~/lib/pictures/api'
import type { DraggedPicture, PictureRef } from '~/lib/pictures/types'
import { CopyPath, focusKeeper, largeWindow } from '../takes/take-viewer'

/**
 * What the picture viewer shows: a row's source picture (row 1's first frame, a bin picture, or the last frame of the take a later
 * row continues, which is not a picture of the app: no `ref`, so no metadata) as this tab fetches it, its download and its place
 * in the workspace.
 */
export type PictureTarget = { label: string; src: string; download: string; path: string | null; ref: PictureRef | null }

const VIEWER = 'scratch-picture-viewer'

// the window's one picture, outside React: another picture opened shows in the same window
let shown: PictureTarget | null = null
const listeners = new Set<() => void>()
const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
const focus = focusKeeper()

/** Opens a row's source picture large in the shared picture window (one window: another picture shows in it). */
export function openPictureViewer(host: PluginHost, target: PictureTarget): void {
  focus.remember()
  shown = target
  for (const listener of listeners) listener()
  openPictureWindow(host, { id: VIEWER, title: 'Picture', group: VIEWER, size: { ...largeWindow(), minWidth: 320, minHeight: 240 }, content: <ScratchPicture /> })
}

/** The picture in the shared viewer, with Send to Detail, Download and the workspace path among its buttons. */
function ScratchPicture() {
  const target = useSyncExternalStore(subscribe, () => shown, () => null)
  const host = usePluginHost()
  // closed: the focus goes back where it was when the viewer opened
  useEffect(() => () => focus.restore(), [])
  const ref = target?.ref ?? null
  const metadata = useQuery({ ...pictureMetadataQuery(ref ?? { source: '', ref: '' }), enabled: Boolean(ref) }).data ?? null
  const detail = host.capabilities.get(imageDetailCapability)
  const path = target?.path ?? null
  const label = target?.label ?? ''
  const src = target?.src ?? ''
  // a take's last frame is not a picture of the app (no ref): only a bin picture goes to Detail, with its metadata
  const sendToDetail = useCallback(() => {
    if (detail && ref) detail.open([{ kind: 'picture', ref, label, thumbnailUrl: src }])
  }, [detail, ref?.source, ref?.ref, label, src])
  const download = target?.download
  const actions = useMemo(() => <>
    <Button asChild size="xs" variant="outline"><a href={download} download title="Download the picture"><Download className="size-3" />Download</a></Button>
    {detail && ref ? <Button size="icon-sm" variant="ghost" aria-label="Send to Detail" title="Send to Detail" onClick={sendToDetail}><ImageUp className="size-3.5" /></Button> : null}
    {path ? <CopyPath path={path} /> : null}
  </>, [download, detail, ref, path, sendToDetail])
  const dragged = useMemo<DraggedPicture[] | null>(() => ref ? [{ ref, label, thumbnailUrl: pictureUrl(ref, 256) }] : null, [ref?.source, ref?.ref, label])
  if (!target) return null
  return <PictureViewer src={target.src} metadata={metadata} title={target.label} actions={actions} drag={dragged} />
}
