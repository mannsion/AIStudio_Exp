import { Maximize, Radio, Scissors } from 'lucide-react'
import { lazy, memo, Suspense, useMemo, useRef } from 'react'
import type { Viewer3DHandle, ViewerLayer } from '~/components/viewer3d'
import { EmptyState } from '~/components/ui/empty-state'
import type { Character, LiveState, Run } from '../../contracts/types'
import { hairShown } from '../../domain/view'
import { fileUrl } from '../api'
import { previewUrl } from '../queries'
import { useOpenPictures } from './pictures'

const Viewer3D = lazy(() => import('~/components/viewer3d').then((module) => ({ default: module.Viewer3D })))

const BUTTON = 'inline-flex h-6 shrink-0 items-center gap-1 rounded px-1.5 text-[11px] outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 text-muted-foreground'

/**
 * The hair stage before its hair is fitted to the character (studio-page shows the 3D view with the fitted hair once a run has it):
 * the hair as the hair model drew it, on the model's own head, in the 3D view, beside the picture the model saw and drew; while it
 * draws, its live picture. A run that made nothing (a bald sculpt) says why in its own words.
 */
export const HairView = memo(function HairView({ character, run, live }: { character: Character; run: Run | null; live: LiveState | null }) {
  const open = useOpenPictures()
  const viewer = useRef<Viewer3DHandle | null>(null)
  const shown = hairShown(run)
  const preview = live?.run?.stage === 'hair' && live.preview?.kind === 'image' ? live.preview : null
  const proxy = shown.kind === 'drawn' ? shown.proxy : null
  const layers = useMemo<ViewerLayer[]>(() => proxy && run
    ? [{ id: 'hair-proxy', label: proxy.label, url: fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: proxy.path }), visible: true, opacity: 1, shading: 'color' }]
    : [], [proxy, run, character.id])

  if (shown.kind === 'nothing') {
    return <EmptyState icon={Scissors} title="No hair made" className="m-4">{shown.note}</EmptyState>
  }
  // the working run's live picture first, as every stage's view shows it; then the picture the shown run kept
  const picture = preview ? { src: previewUrl(preview.url), title: preview.label, live: true }
    : shown.kind === 'drawn' && shown.preview && run
      ? { src: fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: shown.preview.path }), title: shown.preview.label, live: false }
      : null
  if (!proxy && !picture) {
    return <EmptyState icon={Scissors} title="No hair yet" className="m-4">
      {!character.stages.skin.picked
        ? 'The hair is made once the skin is: the skin says whether the sculpt has hair.'
        : run?.status === 'running' || run?.status === 'queued' ? 'The hair model\'s picture shows here as it draws. Its steps are in the activity below.'
        : 'Run this stage: the hair model reads the design\'s picture and draws hair cards and spring chains on its own head.'}
    </EmptyState>
  }
  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex min-h-8 shrink-0 items-center gap-2 border-b border-border/70 px-2 py-1 text-[11px] text-muted-foreground">
      <span className="min-w-0 flex-1 truncate">The hair as the hair model drew it, on its own head. It is fitted to the character's head in a later step.</span>
      {proxy ? <button type="button" onClick={() => viewer.current?.fit()} title="Frame what is shown (or double-click the view)" aria-label="Frame the view" className={BUTTON}><Maximize className="size-3" /></button> : null}
    </div>
    <div className="flex min-h-0 flex-1">
      {proxy
        ? <div className="relative min-h-0 min-w-0 flex-1">
          <Suspense fallback={<p className="grid h-full place-items-center text-small text-muted-foreground">3D view is loading…</p>}>
            <Viewer3D ref={viewer} layers={layers} preset="front" className="absolute inset-0" />
          </Suspense>
          <span className="pointer-events-none absolute top-2 left-2 rounded bg-background/80 px-1.5 py-0.5 text-[10px] text-muted-foreground">{proxy.label}</span>
        </div>
        : null}
      {picture
        ? <figure className={proxy ? 'w-[min(40%,28rem)] shrink-0 border-l border-border p-2' : 'min-w-0 flex-1 p-2'}>
          <button type="button" onClick={() => open([{ src: picture.src, title: picture.title }])} title="Open large"
            className="relative block h-full w-full overflow-hidden rounded-md border border-border bg-muted/40 hover:border-primary">
            <img src={picture.src} alt={picture.title} draggable={false} className="h-full w-full object-contain" />
            <figcaption className="absolute top-1 left-1 inline-flex items-center gap-1 rounded bg-background/80 px-1 py-0.5 text-[10px] text-muted-foreground">
              {picture.live ? <><Radio className="size-2.5 text-sky-600" />Live · </> : null}{picture.title}
            </figcaption>
          </button>
        </figure>
        : null}
    </div>
  </div>
})
