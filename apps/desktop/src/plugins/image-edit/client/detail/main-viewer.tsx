import { useQuery } from '@tanstack/react-query'
import { Columns2, ImagePlus } from 'lucide-react'
import { useMemo, useState } from 'react'
import { RunProgress } from '~/components/image-runs/run-progress'
import { PictureViewer } from '~/components/pictures/viewer'
import { Button } from '~/components/ui/button'
import type { ImageJob } from '~/lib/image-runs/types'
import { pictureMetadataQuery } from '~/lib/pictures/api'
import { detailVersionUrl } from '~/plugins/image-edit/client/detail-api'
import type { DetailSession, DetailVersion } from '~/plugins/image-edit/contracts/detail'
import { detailVersionDrag, detailVersionRef } from '~/plugins/image-edit/contracts/picture'
import { isFailed, isWorking, sizeText } from './detail-common'

/** A slider between two pictures of one box: the older on the left, the newer on the right. */
function CompareSlider({ before, after, beforeLabel, afterLabel }: { before: string; after: string; beforeLabel: string; afterLabel: string }) {
  const [at, setAt] = useState(50)
  return <div className="absolute inset-0">
    <img src={before} alt={beforeLabel} draggable={false} className="absolute inset-0 size-full object-contain" />
    <img src={after} alt={afterLabel} draggable={false} className="absolute inset-0 size-full object-contain" style={{ clipPath: `inset(0 0 0 ${at}%)` }} />
    <div className="pointer-events-none absolute inset-y-0 w-px bg-white/80 shadow" style={{ left: `${at}%` }} />
    <span className="pointer-events-none absolute top-2 left-2 max-w-[40%] truncate rounded bg-black/60 px-1.5 py-0.5 text-[10px] text-white">{beforeLabel}</span>
    <span className="pointer-events-none absolute top-2 right-2 max-w-[40%] truncate rounded bg-black/60 px-1.5 py-0.5 text-[10px] text-white">{afterLabel}</span>
    <input type="range" min={0} max={100} step={0.5} value={at} aria-label="Compare with the version it came from" onChange={(event) => setAt(Number(event.target.value))}
      className="absolute inset-x-6 bottom-3 accent-primary" />
  </div>
}

/**
 * The main picture, filling the center, in the shared picture viewer (zoom and pan, vision, drag grip; its details are tabs of the
 * side pane, so the viewer shows none) with A/B
 * compare against the version it came from as its own action. Comparing puts the slider in the viewer's `stage` slot (it
 * replaces the picture area; the action leaves it again). Pictures dropped here set the main picture (the page's drop zone around it).
 */
export function MainViewer({ session, version, job, compare, onCompare, working = [] }: {
  session: DetailSession
  version: DetailVersion | null
  job: ImageJob | null
  compare: boolean
  onCompare: (on: boolean) => void
  /** Versions being made while another is shown (newest first): their progress floats over the picture, so work is never invisible. */
  working?: readonly { version: DetailVersion; job: ImageJob | null }[]
}) {
  const progress = working.length
    ? <div className="pointer-events-none absolute inset-x-0 top-2 z-10 flex flex-col items-center gap-1.5">
        {working.slice(0, 3).map(({ version: item, job: run }) => <div key={item.id} className="pointer-events-auto flex w-80 max-w-[90%] flex-col gap-1 rounded-md border border-border bg-popover/95 px-3 py-2 text-small shadow-lg">
          <span className="truncate font-medium" title={item.label}>Making: {item.label}</span>
          {run ? <RunProgress job={run} compact className="w-full" /> : <span className="text-muted-foreground">{item.status === 'queued' ? 'Waiting for the one before it' : 'Starting'}</span>}
        </div>)}
        {working.length > 3 ? <span className="rounded bg-popover/95 px-2 py-0.5 text-[11px] text-muted-foreground shadow">+{working.length - 3} more</span> : null}
      </div>
    : null
  const parent = version?.parentId ? session.versions.find((item) => item.id === version.parentId && item.status === 'complete') : undefined
  const done = version?.status === 'complete'
  const comparing = compare && Boolean(parent) && done
  const sessionId = session.id
  const versionId = version?.id ?? ''
  const label = version?.label ?? ''
  const ref = useMemo(() => detailVersionRef(sessionId, versionId), [sessionId, versionId])
  const metadata = useQuery({ ...pictureMetadataQuery(ref), enabled: done }).data ?? null
  const drag = useMemo(() => done ? [detailVersionDrag({ sessionId, versionId, label, thumbnailUrl: detailVersionUrl(sessionId, versionId, 200) })] : null, [done, sessionId, versionId, label])
  const toggle = useMemo(() => () => onCompare(!compare), [onCompare, compare])
  const compareButton = <Button size="icon-sm" variant={compare ? 'secondary' : 'ghost'} aria-label="Compare with the version it came from" aria-pressed={compare}
    title={parent ? 'Compare with the version it came from' : 'Nothing to compare with'} disabled={!parent} onClick={toggle}><Columns2 className="size-3.5" /></Button>
  const subtitle = version
    ? `${sizeText(version)}${version.by === 'agent' ? ' · by the agent' : ''}${version.used.length ? ` · with ${version.used.map((item) => item.name).join(', ')}` : ''}${parent ? ` · from ${parent.label}` : ''}`.replace(/^ · /, '')
    : undefined

  const parentId = parent?.id
  const parentLabel = parent?.label ?? ''
  const stage = useMemo(() => comparing && parentId
    ? <CompareSlider before={detailVersionUrl(sessionId, parentId)} after={detailVersionUrl(sessionId, versionId)} beforeLabel={parentLabel} afterLabel={label} />
    : undefined, [comparing, parentId, parentLabel, sessionId, versionId, label])

  if (version && done) {
    return <div className="relative h-full min-h-0">
      <PictureViewer src={detailVersionUrl(sessionId, versionId)} metadata={metadata} title={label} subtitle={subtitle} drag={drag} actions={compareButton} stage={stage} details={false} />
      {progress}
    </div>
  }
  return <div className="flex h-full min-h-0 flex-col">
    <div className="relative min-h-0 flex-1 bg-muted/40">
      {progress}
      {!version
        ? <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-8 text-center text-muted-foreground">
            <ImagePlus className="size-10 text-muted-foreground/50" />
            <p className="text-ui font-medium text-foreground">Drop the main picture here</p>
            <p className="max-w-sm text-small">Drag a picture from Image › Import, Image › Make or a Bulk board. References go on the shelf.</p>
          </div>
        : <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center text-ui text-muted-foreground">
              {isWorking(version) && job ? <RunProgress job={job} compact className="w-72 max-w-full" /> : null}
              {isWorking(version) && !job ? <p>{version.status === 'queued' ? 'Waiting in the queue' : 'Running'}</p> : null}
              {isFailed(version) ? <p className="max-w-md break-words text-destructive">{version.status === 'cancelled' ? 'Stopped before it finished.' : version.error ?? 'It failed.'}</p> : null}
            </div>}
    </div>
    <div className="flex h-9 shrink-0 items-center gap-2 border-t border-border px-3 text-small">
      <span className="min-w-0 flex-1 truncate" title={label}>
        {version ? <><span className="font-medium">{label}</span>{subtitle ? <span className="text-muted-foreground"> · {subtitle}</span> : null}</> : 'No main picture'}
      </span>
    </div>
  </div>
}
