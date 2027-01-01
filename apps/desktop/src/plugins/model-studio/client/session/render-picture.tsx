import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import { PictureViewer, openPictureWindow, pictureWindowSize } from '~/components/pictures/viewer'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import { pictureMetadataQuery, pictureUrl } from '~/lib/pictures/api'
import type { DraggedPicture, PictureMetadata } from '~/lib/pictures/types'
import type { AppPolicies } from '~/lib/policies/schema'
import { forgePictureRef } from '../../domain/picture'
import { forgeRenderUrl } from '../api'

/** What a drag of one finished render carries: the picture, a thumbnail, and the forge agent's own attachment for it (metadata too when it is at hand). */
export function renderDraggedPicture(sessionId: string, render: { id: string; label: string }, metadata?: PictureMetadata | null): DraggedPicture {
  const ref = forgePictureRef(sessionId, render.id)
  return {
    ref, label: render.label, thumbnailUrl: pictureUrl(ref, 160), ...(metadata ? { metadata } : {}),
    attachment: { kind: 'forge-render', sessionId, renderId: render.id, label: render.label },
  }
}

/** A finished render's picture metadata (refreshed when the picture changes) and the drag items for it. */
export function useRenderPicture(sessionId: string, render: { id: string; label: string; status: string } | null) {
  const done = render?.status === 'complete'
  const ref = useMemo(() => forgePictureRef(sessionId, render?.id ?? ''), [sessionId, render?.id])
  const metadata = useQuery({ ...pictureMetadataQuery(ref), enabled: done }).data ?? null
  const label = render?.label
  const id = render?.id
  const drag = useMemo(() => done && id ? [renderDraggedPicture(sessionId, { id, label: label ?? '' }, metadata)] : null, [done, sessionId, id, label, metadata])
  return { ref, metadata: done ? metadata : null, drag }
}

/** One render in the shared picture viewer (the window's content, or any large view). */
export function RenderViewer({ sessionId, renderId, label }: { sessionId: string; renderId: string; label: string }) {
  const render = useMemo(() => ({ id: renderId, label, status: 'complete' }), [renderId, label])
  const { metadata, drag } = useRenderPicture(sessionId, render)
  return <PictureViewer src={forgeRenderUrl(sessionId, renderId)} metadata={metadata} title={label} drag={drag} />
}

/** Opens a render in a floating picture window (it never blocks the app; one window per session reuses its place). */
export function openRenderViewer(host: PluginHost, policies: AppPolicies, sessionId: string, render: { id: string; label: string }) {
  return openPictureWindow(host, {
    id: 'forge-render-viewer', title: render.label, group: 'forge-render', size: pictureWindowSize(policies),
    content: <RenderViewer sessionId={sessionId} renderId={render.id} label={render.label} />,
  })
}
