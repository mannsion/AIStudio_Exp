import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo } from 'react'
import { PickDialog, type PickGroup, type PickItem } from '~/components/pictures/pick-dialog'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import type { ImportPickerProps } from '~/lib/plugins/capabilities/image-import'
import { usePolicies } from '~/lib/policies/context'
import { importFolders, importRef, inFolder } from '~/plugins/image-edit/domain/import'
import { importImageUrl, importsQuery } from './api'
import { draggedImport } from './dragged'

/**
 * "Add from imports" (`image-import@1`): a dialog over the pictures that finished importing, searchable by name, folder,
 * caption and tags, filtered by folder. It answers the chosen pictures as a drag of them would carry them, with their metadata.
 */
export function ImportPicker({ open, onOpenChange, onPick, max = 1, title, confirmLabel }: ImportPickerProps) {
  const queryClient = useQueryClient()
  const sizes = usePolicies().ui.gallery.sizes
  const edge = (sizes.find((item) => item.label === 'S') ?? sizes[0]!).edge
  const list = useQuery({ ...importsQuery, enabled: open }).data?.pictures
  const imported = useMemo(() => (list ?? []).filter((item) => item.status === 'imported'), [list])
  const items = useMemo<PickItem[]>(() => imported.map((item) => ({
    key: item.id, src: importImageUrl(item.id, 256), label: item.name, group: item.folder,
    detail: `${item.folder}\n${item.caption}\n${item.tags.join(' ')}`.trim(),
  })), [imported])
  // a folder holds its sub-folders' pictures; its entry is indented by depth
  const groups = useMemo<PickGroup[]>(() => importFolders(imported).map(({ folder, count }) => ({
    key: folder, label: folder.split('/').pop() ?? folder, count, depth: folder.split('/').length - 1,
    match: (item: PickItem) => inFolder(item.group ?? '', folder),
  })), [imported])

  const pick = useCallback(async (keys: readonly string[]) => {
    const byId = new Map(imported.map((item) => [item.id, item]))
    const pictures = await Promise.all(keys.map(async (id) => {
      const metadata = await queryClient.fetchQuery(pictureMetadataQuery(importRef(id)))
      return draggedImport(byId.get(id) ?? { id, name: metadata?.label ?? 'Picture' }, metadata ?? undefined)
    }))
    onPick(pictures)
  }, [imported, queryClient, onPick])

  return <PickDialog open={open} onOpenChange={onOpenChange} title={title} description="Choose pictures from Image › Import." confirmLabel={confirmLabel} max={max}
    items={items} search groups={groups} allLabel="All folders" loading={!list} edge={edge} empty="Nothing imported yet. Bring pictures in with Image › Import first." onPick={pick} />
}
