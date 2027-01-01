import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'
import { openPictureWindow, PictureViewer, pictureWindowSize } from '~/components/pictures/viewer'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import type { AppPolicies } from '~/lib/policies/schema'
import { editImageUrl } from '~/plugins/image-edit/client/api'
import { editPictureRef, editVersionDrag } from '~/plugins/image-edit/contracts/picture'
import type { EditVersion } from '~/plugins/image-edit/contracts/types'

/**
 * A version's full picture in a floating window beside the app, in the shared picture viewer (zoom, vision, metadata,
 * drag grip). One window per version, so several can sit side by side to compare.
 */
export function openVersionWindow(boardId: string, stackId: string, stackName: string, version: EditVersion, policies: AppPolicies, host: PluginHost) {
  openPictureWindow(host, {
    id: `edit-version:${version.id}`,
    title: `${stackName} · ${version.label}`,
    group: 'edit-version',
    size: pictureWindowSize(policies),
    content: <VersionPicture boardId={boardId} stackId={stackId} version={version} />,
  })
}

function VersionPicture({ boardId, stackId, version }: { boardId: string; stackId: string; version: EditVersion }) {
  const ref = useMemo(() => editPictureRef(boardId, stackId, version.id), [boardId, stackId, version.id])
  const metadata = useQuery(pictureMetadataQuery(ref)).data ?? null
  const drag = useMemo(() => [editVersionDrag({ boardId, stackId, versionId: version.id, label: version.label, thumbnailUrl: editImageUrl(boardId, stackId, version.id, 200) })], [boardId, stackId, version.id, version.label])
  return <PictureViewer src={editImageUrl(boardId, stackId, version.id)} metadata={metadata} title={version.label} drag={drag} />
}
