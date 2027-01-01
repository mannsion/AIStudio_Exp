import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query'
import { Braces, ImageUp } from 'lucide-react'
import { useEffect } from 'react'
import { PictureJson, PictureViewer, openPictureWindow, pictureWindowSize } from '~/components/pictures/viewer'
import { usePluginHost } from '~/lib/plugins/host/context'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState, LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { imageDetailCapability } from '~/lib/plugins/capabilities/image-detail'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import { scratchPictureRef } from '~/plugins/image-edit/make/contracts/picture'
import { scratchImageLocationQuery, scratchImageUrl, scratchMetadataQuery, scratchThumbnailUrl } from '~/plugins/image-edit/make/client/api'
import { usePolicies } from '~/lib/policies/context'
import type { AppPolicies } from '~/lib/policies/schema'
import { dismissDeleteProblem, useDeletedImages, useDeleteImages, useDeleteProblem } from '~/plugins/image-edit/make/client/gallery/delete-images'
import { draggedScratchImage } from '~/plugins/image-edit/make/client/pictures'
import { setFocusedImageId, showInViewer, useViewerImage } from '~/plugins/image-edit/make/client/viewer/viewer-store'

/**
 * Floating windows for Make images: one picture viewer (opening an image shows it there; arrows step through its
 * session) and the image's metadata, both the shared picture components. They float over the app without blocking it.
 * Usable from anywhere (gallery, agent chats, the hero studio).
 */
export type ScratchImageRef = { sessionId: string; imageId: string; label?: string }

const VIEWER = 'scratch-image-viewer'

export function openImageViewer(ref: ScratchImageRef, policies: AppPolicies, host: PluginHost) {
  showInViewer({ sessionId: ref.sessionId, imageId: ref.imageId })
  openPictureWindow(host, { id: VIEWER, title: 'Image', group: VIEWER, size: pictureWindowSize(policies), content: <ImageViewer /> })
}

export function openImageMetadata(ref: ScratchImageRef, policies: AppPolicies, host: PluginHost) {
  openPictureWindow(host, {
    id: `scratch-metadata:${ref.imageId}`, title: `Metadata${ref.label ? ` · ${ref.label}` : ''}`, icon: Braces, group: 'scratch-image-metadata',
    size: pictureWindowSize(policies, 'metadata'), content: <MetadataView sessionId={ref.sessionId} imageId={ref.imageId} />,
  })
}

/**
 * The viewer: the shared picture viewer on the image shown, stepping through the session's gallery (newest first: ← newer,
 * → older, ↑ ↓ the same). Delete (or its button) deletes the image at once and moves on to the next one; Esc closes and
 * returns the grid's cursor to the image shown last.
 */
function ImageViewer() {
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const shown = useViewerImage()
  const sessionId = shown?.sessionId ?? ''
  const current = shown?.imageId ?? ''
  // where the image is in its session (newest first) and its neighbours, wherever it is: one small lookup per step
  const location = useQuery({ ...scratchImageLocationQuery(sessionId || null, current, '', null), enabled: Boolean(sessionId && current), placeholderData: keepPreviousData })
  const metadata = useQuery({ ...pictureMetadataQuery(scratchPictureRef(sessionId, current)), enabled: Boolean(sessionId && current) })
  const deleted = useDeletedImages()
  const deleteImages = useDeleteImages(sessionId)
  const problem = useDeleteProblem(sessionId)
  const shownHere = location.data?.image?.id === current
  const image = shownHere ? location.data!.image : null
  const index = shownHere ? location.data!.index ?? -1 : -1
  // a neighbour deleted a moment ago (the answer may still name it) is stepped over until the lists are read again
  const live = <T extends { id: string }>(item: T | null): T | null => item && !deleted[item.id] ? item : null
  const previous = shownHere ? live(location.data!.previous) : null
  const next = shownHere ? live(location.data!.next) : null
  // deleted from the gallery while shown here, with nothing to move on to
  const gone = Boolean(current && deleted[current])

  // Its neighbours load ahead, the picture and its place, so a step or a Delete moves on at once.
  useEffect(() => {
    for (const neighbour of [previous, next]) {
      if (!neighbour) continue
      new Image().src = scratchImageUrl(sessionId, neighbour.id)
      void queryClient.prefetchQuery(scratchImageLocationQuery(sessionId, neighbour.id, '', null))
    }
    // the neighbours' ids decide; their objects change with every answer
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queryClient, sessionId, previous?.id, next?.id])
  // The grid's keyboard cursor follows wherever the preview steps (set where the step happens, not from an effect), so
  // closing the preview returns to the image shown last.
  const go = (target: { id: string } | null) => {
    if (!target) return
    showInViewer({ sessionId, imageId: target.id })
    if (sessionId) setFocusedImageId(sessionId, target.id)
  }
  /** Deletes the image at once (no question) and moves on to the next one, else the one before; with none left it closes. */
  const remove = () => {
    if (!sessionId || !shownHere || gone) return
    const target = next ?? previous
    deleteImages([current])
    if (target) go(target)
    else host.windows.close(VIEWER)
  }

  if (!shown) return null
  const label = image?.label ?? metadata.data?.label ?? '…'
  const detail = host.capabilities.get(imageDetailCapability)
  return <div
    className="flex h-full min-h-0 flex-col"
    onKeyDown={(event) => {
      if (event.key === 'ArrowUp') { event.preventDefault(); go(previous) }
      else if (event.key === 'ArrowDown') { event.preventDefault(); go(next) }
      else if (event.key === 'Escape') { event.preventDefault(); if (sessionId && current) setFocusedImageId(sessionId, current); host.windows.close(VIEWER) }
    }}
  >
    {gone
      ? <p className="flex min-h-0 flex-1 items-center justify-center bg-black/85 text-small text-white/70">This image was deleted.</p>
      : <PictureViewer
        className="h-auto min-h-0 flex-1"
        src={scratchImageUrl(sessionId, current)}
        metadata={metadata.data ?? null}
        title={label}
        subtitle={image?.prompt || undefined}
        steps={{ previous: previous ? () => go(previous) : undefined, next: next ? () => go(next) : undefined, index: index >= 0 ? index : undefined, total: index >= 0 ? location.data?.total : undefined }}
        drag={image ? [draggedScratchImage({ sessionId, imageId: current, label: image.label }, metadata.data)] : null}
        onDelete={shownHere ? remove : undefined}
        actions={detail
          ? <Button size="icon-sm" variant="ghost" aria-label="Send to Detail" title="Send to Detail" disabled={!image} onClick={() => detail.open([{ kind: 'picture', ref: scratchPictureRef(sessionId, current), label: image?.label ?? 'Image', thumbnailUrl: scratchThumbnailUrl(sessionId, current, 96) }])}><ImageUp className="size-3.5" /></Button>
          : null}
      />}
    <ErrorLine variant="banner" message={problem} onClear={() => dismissDeleteProblem(sessionId)} className="m-2 shrink-0" />
  </div>
}

/** The image's metadata as JSON: the picture's, with the image's own metadata.json record as `extra`. */
function MetadataView({ sessionId, imageId }: { sessionId: string; imageId: string }) {
  const picture = useQuery(pictureMetadataQuery(scratchPictureRef(sessionId, imageId)))
  const record = useQuery(scratchMetadataQuery(sessionId, imageId))
  if (record.isError) return <ErrorLine variant="inline" message={errorMessage(record.error)} className="p-3" />
  if (picture.isPending || record.isPending) return <LoadingLine what="the metadata" className="p-3" />
  if (!record.data) return <EmptyState variant="inline" title="This image is no longer in its session." className="m-3" />
  return <PictureJson metadata={picture.data ?? null} extra={record.data as unknown as Record<string, unknown>} />
}
