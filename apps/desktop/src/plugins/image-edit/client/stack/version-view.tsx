import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, LoaderCircle } from 'lucide-react'
import { useMemo } from 'react'
import { Button } from '~/components/ui/button'
import { RunProgress } from '~/components/image-runs/run-progress'
import { PictureViewer } from '~/components/pictures/viewer'
import type { ImageJob } from '~/lib/image-runs/types'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import { editImageUrl } from '~/plugins/image-edit/client/api'
import { editPictureRef, editVersionDrag } from '~/plugins/image-edit/contracts/picture'
import type { EditStack, EditVersion } from '~/plugins/image-edit/contracts/types'
import { isWorking, operationText, sizeText, type VersionActionHandlers, VersionActions } from './version-tile'

/**
 * One version large inside the stack panel's square: the picture (contained), what it is (label, operation, size, the
 * version it came from), ←/→ through the stack's versions (the panel handles the keys) and the same actions as the tile.
 */
export function VersionView({ boardId, stack, version, job, handlers, position, onBack, onStep, onGoto }: {
  boardId: string
  stack: EditStack
  version: EditVersion
  job: ImageJob | null
  handlers: VersionActionHandlers
  /** Where it is among the versions the arrows move through. */
  position: { index: number; total: number }
  onBack(): void
  /** -1 / +1 through the versions; null at either end */
  onStep: { previous: (() => void) | null; next: (() => void) | null }
  /** Shows another version in this view (the one it came from). */
  onGoto(version: EditVersion): void
}) {
  const parent = version.parentId ? stack.versions.find((item) => item.id === version.parentId) : null
  const done = version.status === 'complete'
  const ref = useMemo(() => editPictureRef(boardId, stack.id, version.id), [boardId, stack.id, version.id])
  const metadata = useQuery({ ...pictureMetadataQuery(ref), enabled: done }).data ?? null
  const drag = useMemo(() => done ? [editVersionDrag({ boardId, stackId: stack.id, versionId: version.id, label: version.label, thumbnailUrl: editImageUrl(boardId, stack.id, version.id, 200) })] : null, [done, boardId, stack.id, version.id, version.label])
  const steps = useMemo(() => ({ previous: onStep.previous ?? undefined, next: onStep.next ?? undefined, index: position.index, total: position.total }), [onStep.previous, onStep.next, position.index, position.total])
  return <div className="flex min-h-0 flex-1 flex-col">
    <div className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border px-3 py-2 text-small">
      <Button size="sm" variant="ghost" onClick={onBack}><ArrowLeft className="size-3.5" />All versions</Button>
      <span className="min-w-0 flex-1 truncate font-medium" title={version.label}>{version.label}</span>
      {done ? null : <span className="tabular-nums text-muted-foreground">{position.index + 1} of {position.total}</span>}
    </div>
    {done
      ? <PictureViewer className="min-h-0 flex-1" src={editImageUrl(boardId, stack.id, version.id)} metadata={metadata} title={version.label} subtitle={operationText(version)} steps={steps} drag={drag} />
      : <div className="relative min-h-0 flex-1 bg-muted/40">
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center text-ui text-muted-foreground">
            {isWorking(version) && job ? <RunProgress job={job} compact className="w-72 max-w-full" /> : null}
            {isWorking(version) && !job ? <><LoaderCircle className="size-5" />{version.status === 'queued' ? 'Waiting in the queue' : 'Running'}</> : null}
            {version.status === 'failed' || version.status === 'cancelled'
              ? <p className="max-w-md break-words text-destructive">{version.status === 'cancelled' ? 'Stopped before it finished.' : version.error ?? 'It failed.'}</p>
              : null}
          </div>
        </div>}
    <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-t border-border px-3 py-2 text-small">
      <span className="text-muted-foreground">
        {version.improved ? 'Improved' : operationText(version)}{version.improved ? ' · not editable' : ''}{sizeText(version) ? ` · ${sizeText(version)}` : ''}
        {parent ? <> · from <button type="button" className="underline-offset-2 hover:underline" onClick={() => onGoto(parent)}>{parent.label}</button></> : null}
      </span>
      <span className="flex flex-1 flex-wrap items-center justify-end gap-1.5">
        <VersionActions boardId={boardId} stackId={stack.id} stackName={stack.name} version={version} isOriginal={stack.original === version.id} isPick={stack.pick === version.id} handlers={handlers} compact={false} />
      </span>
    </div>
  </div>
}
