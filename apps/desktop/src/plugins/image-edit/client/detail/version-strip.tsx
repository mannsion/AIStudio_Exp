import * as Popover from '@radix-ui/react-popover'
import { Crown, FileX2, LoaderCircle, Paperclip, RotateCcw, Square, Trash2, Undo2 } from 'lucide-react'
import { type FormEvent, memo, useCallback, useId, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { Input } from '~/components/ui/input'
import { Progress } from '~/components/ui/progress'
import { plural } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import type { ImageJob } from '~/lib/image-runs/types'
import { startPictureDrag } from '~/components/pictures/drag'
import { Strip, type StripCell } from '~/components/pictures/strip'
import { cn } from '~/lib/utils'
import {
  addDetailReferenceFromVersion, cancelDetailWork, detailVersionUrl, discardDetailVersions, makeDetailMain, resetDetailSession, retryDetailVersion, undoDetailMain,
} from '~/plugins/image-edit/client/detail-api'
import type { DetailSession, DetailVersion } from '~/plugins/image-edit/contracts/detail'
import { detailVersionDrag } from '~/plugins/image-edit/contracts/picture'
import { isFailed, isWorking, wordName } from './detail-common'

const THUMB = 160

const versionKey = (version: DetailVersion) => version.id

/** The version a Use as reference button names: the picture becomes a reference under the name typed. */
function ReferenceName({ session, version, onDone }: { session: DetailSession; version: DetailVersion; onDone: () => void }) {
  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const { busy, error, run, clear } = useAction()
  const inputId = useId()
  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => {
      await addDetailReferenceFromVersion({ data: { sessionId: session.id, versionId: version.id, name: name.trim() } })
      setOpen(false)
      onDone()
    })
  }
  return <Popover.Root open={open} onOpenChange={(next) => { setOpen(next); clear(); if (next) setName(wordName(version.label)) }}>
    <Popover.Trigger asChild>
      <Button size="xs" variant="outline" disabled={version.status !== 'complete'} title="Use this version as a reference picture"><Paperclip className="size-3" />Use as reference</Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content side="top" align="start" sideOffset={6} className="z-50 w-64 rounded-lg border border-border bg-popover p-3 text-popover-foreground shadow-xl outline-none">
        <form onSubmit={submit} className="space-y-2">
          <FormField size="sm" label="Name it (instructions say {{name}})" htmlFor={inputId}>
            <Input id={inputId} autoFocus aria-label="Reference name" value={name} maxLength={32} onChange={(event) => setName(event.target.value)} onFocus={(event) => event.currentTarget.select()} />
          </FormField>
          <ErrorLine variant="inline" message={error} />
          <div className="flex justify-end gap-2">
            <Button type="button" size="xs" variant="outline" onClick={() => setOpen(false)}>Cancel</Button>
            <Button type="submit" size="xs" disabled={busy || !name.trim()}>Add</Button>
          </div>
        </form>
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

/** One version's thumbnail. Memoized by what it shows, so the strip's other changes never redraw it; a complete one drags out as a picture. */
const Tile = memo(function Tile({ sessionId, isMain, isOriginal, version, selected, job, onSelect }: { sessionId: string; isMain: boolean; isOriginal: boolean; version: DetailVersion; selected: boolean; job: ImageJob | null; onSelect: (versionId: string) => void }) {
  const fraction = job?.progress && job.progress.max > 0 ? Math.min(1, job.progress.value / job.progress.max) : null
  return <button type="button" data-version={version.id} aria-label={version.label} aria-pressed={selected} title={version.label} onClick={() => onSelect(version.id)}
    draggable={version.status === 'complete'}
    onDragStart={(event) => startPictureDrag(event, [detailVersionDrag({ sessionId: sessionId, versionId: version.id, label: version.label, thumbnailUrl: detailVersionUrl(sessionId, version.id, THUMB) })])}
    className={cn('relative size-20 shrink-0 overflow-hidden rounded-md border bg-muted/50 outline-none focus-visible:ring-2 focus-visible:ring-ring',
      selected ? 'border-primary ring-2 ring-primary/40' : 'border-border hover:border-primary/50')}>
    {version.status === 'complete'
      ? <img src={detailVersionUrl(sessionId, version.id, THUMB)} alt="" draggable={false} loading="lazy" className="pointer-events-none absolute inset-0 size-full object-contain" />
      : null}
    {isWorking(version)
      ? <span className="absolute inset-0 flex flex-col items-center justify-center gap-1 p-1 text-center text-[10px] text-muted-foreground">
          <LoaderCircle className={cn('size-4', (version.status === 'running' || job) && 'animate-spin')} />
          {/* the run's own stage once it has one (fetching models, sampling…), whatever the version still says */}
          <span className="line-clamp-2">{job?.stage ?? (version.status === 'queued' ? 'Waiting for the one before it' : 'Starting')}</span>
          {version.status === 'running' || job
            ? <Progress fraction={fraction} size="sm" className="w-3/4" />
            : null}
        </span>
      : null}
    {isFailed(version)
      ? <span className="absolute inset-0 flex flex-col items-center justify-center gap-0.5 text-[10px] text-destructive"><FileX2 className="size-4" />{version.status === 'cancelled' ? 'Stopped' : 'Failed'}</span>
      : null}
    {isMain ? <span className="pointer-events-none absolute top-1 left-1 flex items-center gap-0.5 rounded bg-primary px-1 py-0.5 text-[9px] font-medium text-primary-foreground shadow"><Crown className="size-2.5" />Main</span> : null}
    {isOriginal && !isMain ? <span className="pointer-events-none absolute top-1 left-1 rounded bg-secondary px-1 py-0.5 text-[9px] font-medium text-secondary-foreground shadow">Original</span> : null}
  </button>
})

/**
 * The main picture's history along the bottom: thumbnails newest first, the main marked, queued and running versions with
 * their progress, and the selected version's actions (Make main, Undo, Use as reference, Retry, Stop, Discard).
 */
export function VersionStrip({ session, versions, selectedId, jobs, onSelect, onChanged }: {
  session: DetailSession
  /** newest first */
  versions: readonly DetailVersion[]
  selectedId: string | null
  jobs: ReadonlyMap<string, ImageJob>
  onSelect: (versionId: string) => void
  onChanged: () => void
}) {
  const selected = versions.find((item) => item.id === selectedId) ?? null
  const main = session.versions.find((item) => item.id === session.main) ?? null
  const { busy, error, run } = useAction()
  async function act(action: () => Promise<unknown>) {
    await run(action)
    onChanged()
  }
  const sessionId = session.id
  const { main: mainId, original: originalId } = session
  const renderTile = useCallback((version: DetailVersion, cell: StripCell) => <Tile sessionId={sessionId} isMain={mainId === version.id} isOriginal={originalId === version.id}
    version={version} selected={cell.selected} job={jobs.get(version.id) ?? null} onSelect={onSelect} />, [sessionId, mainId, originalId, jobs, onSelect])
  const done = selected?.status === 'complete'
  return <div className="flex shrink-0 flex-col gap-1.5 border-t border-border px-3 py-2">
    <div className="flex min-h-6 flex-wrap items-center gap-1.5">
      <span className="mr-1 text-small font-medium text-muted-foreground">{plural(versions.length, 'version')}</span>
      {selected && done && session.main !== selected.id
        ? <Button size="xs" variant="outline" disabled={busy} title="Make this the main picture" onClick={() => void act(() => makeDetailMain({ data: { sessionId, versionId: selected.id } }))}><Crown className="size-3" />Make main</Button> : null}
      <Button size="xs" variant="outline" disabled={busy || !main?.parentId} title="Put the main picture back to the version it came from (Ctrl+Z)" onClick={() => void act(() => undoDetailMain({ data: { sessionId } }))}><Undo2 className="size-3" />Undo</Button>
      {session.versions.length
        ? <Button size="xs" variant="outline" disabled={busy} title="Empty the session: stop its work and remove every version, the main picture included (the references stay)" onClick={() => void act(() => resetDetailSession({ data: { sessionId } }))}
            className="text-destructive hover:text-destructive"><RotateCcw className="size-3" />Reset</Button> : null}
      {main && session.main !== session.original && !isWorking(main) && !(selected && selected.id === main.id)
        ? <Button size="xs" variant="outline" disabled={busy} title="Delete the main picture; the version it came from becomes main" onClick={() => void act(() => discardDetailVersions({ data: { sessionId, versionIds: [main.id] } }))}
            className="text-destructive hover:text-destructive"><Trash2 className="size-3" />Discard main</Button> : null}
      {selected && done ? <ReferenceName session={session} version={selected} onDone={onChanged} /> : null}
      {selected && isWorking(selected) ? <Button size="xs" variant="outline" disabled={busy} onClick={() => void act(() => cancelDetailWork({ data: { sessionId, versionIds: [selected.id] } }))}><Square className="size-3 fill-current" />Stop</Button> : null}
      {selected && isFailed(selected) ? <Button size="xs" variant="outline" disabled={busy} onClick={() => void act(() => retryDetailVersion({ data: { sessionId, versionId: selected.id } }))}><RotateCcw className="size-3" />Retry</Button> : null}
      {selected && session.original !== selected.id && !isWorking(selected)
        ? <Button size="xs" variant="outline" disabled={busy} title="Delete this version (its children move up)" onClick={() => void act(() => discardDetailVersions({ data: { sessionId, versionIds: [selected.id] } }))}
            className="text-destructive hover:text-destructive"><Trash2 className="size-3" />Discard</Button> : null}
      <span className="ml-auto text-[10px] text-muted-foreground">← → step · Ctrl+Z undo</span>
    </div>
    <ErrorLine variant="inline" message={error} />
    <Strip items={versions} getKey={versionKey} selectedKey={selectedId} renderTile={renderTile} label="Versions"
      empty={<EmptyState variant="inline" title="No versions yet. Drop the main picture to begin." className="my-2" />} />
  </div>
}
