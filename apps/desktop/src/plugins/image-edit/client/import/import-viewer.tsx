import { useQuery } from '@tanstack/react-query'
import { RotateCcw } from 'lucide-react'
import { useMemo, useState } from 'react'
import { PictureViewer } from '~/components/pictures/viewer'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import { importRef } from '~/plugins/image-edit/domain/import'
import { importImageUrl, importsQuery } from './api'
import { draggedImport } from './dragged'

/**
 * The picture viewer (shared `PictureViewer`) over a snapshot of the gallery's ids, stepping with ← →. It follows the
 * live list, so a picture removed meanwhile steps on to its neighbour; a failed one offers Retry.
 */
export function ImportViewer({ ids, start, onRetry, onRemove }: { ids: readonly string[]; start: string; onRetry(id: string): void; onRemove(id: string): void }) {
  const list = useQuery(importsQuery).data?.pictures
  const alive = useMemo(() => {
    const present = new Set(list?.map((item) => item.id))
    return list ? ids.filter((id) => present.has(id)) : [...ids]
  }, [ids, list])
  const [shown, setShown] = useState(start)
  const found = alive.indexOf(shown)
  const index = found >= 0 ? found : Math.min(Math.max(0, ids.indexOf(shown)), Math.max(0, alive.length - 1))
  const id = alive[index]
  const item = useMemo(() => list?.find((candidate) => candidate.id === id), [list, id])
  const metadata = useQuery({ ...pictureMetadataQuery(importRef(id ?? '')), enabled: Boolean(id) }).data ?? null
  if (!id || !item) return <EmptyState variant="inline" title="That picture is no longer imported." className="m-6" />
  const step = (offset: number) => setShown(alive[index + offset] ?? id)
  return <PictureViewer
    src={importImageUrl(id)}
    metadata={metadata}
    title={item.name}
    subtitle={item.folder || undefined}
    steps={{ previous: index > 0 ? () => step(-1) : undefined, next: index < alive.length - 1 ? () => step(1) : undefined, index, total: alive.length }}
    drag={item.status === 'imported' ? [draggedImport(item, metadata ?? undefined)] : null}
    onDelete={() => onRemove(id)}
    actions={item.status === 'failed' ? <Button size="sm" variant="outline" onClick={() => onRetry(id)}><RotateCcw className="size-3.5" />Retry</Button> : undefined}
  />
}
