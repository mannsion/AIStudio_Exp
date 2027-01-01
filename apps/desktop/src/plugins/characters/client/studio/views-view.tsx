import { Camera, Radio } from 'lucide-react'
import { useMemo } from 'react'
import { EmptyState } from '~/components/ui/empty-state'
import { Tabs } from '~/components/ui/tabs'
import { usePluginRemembered } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import type { Character, LiveState, Run, RunFile } from '../../contracts/types'
import { ringFiles } from '../../domain/files'
import { VIEWS_SHOW_LABELS, type ViewsShow, isViewsShow, viewPictures, viewPlacement } from '../../domain/view'
import { fileUrl } from '../api'
import { remembered } from '../paths'
import { previewUrl } from '../queries'
import { type Shown, useOpenPictures } from './pictures'

/**
 * The eye-level ring's and the raised cameras' radius, and the tiles' widths, as shares of the square. The tiles are square, as the
 * views are: neighbours on the outer ring stand 0.765 × RING apart (29%), more than a tile and its caption; a raised view stands
 * (RING − INNER) × 0.707 from the eye-level view under it on both axes, more than half of their two widths, and clear of the middle.
 */
const RING = 38
const INNER = 16
const TILE = 18
const INNER_TILE = 12
/** The live picture sits in the top right corner, which the ring leaves free. */
const LIVE_TILE = 13

/** `caption`: the camera's own name under its tile (the ring's heading says whose views these are); `title` says it in full. */
type Placed = Shown & { id: string; caption: string; azimuth: number; elevation: number; inner: boolean; onRing: boolean }
type Ring = 'body' | 'head'
const RING_LABELS: Record<Ring, string> = { body: 'Body', head: 'Head' }

/** A camera on the screen: the front at the bottom, the subject's left (azimuth 90) at the right, as seen from above. */
const spot = (azimuth: number, radius: number) => {
  const angle = (azimuth * Math.PI) / 180
  return { x: 50 + radius * Math.sin(angle), y: 50 + radius * Math.cos(angle) }
}

const SHOW_HELP: Record<ViewsShow, string> = {
  views: 'Each view in the character\'s own colours: what the skeleton and the paint read.',
  sculptor: 'The copies the sculptor reads: dark hair and eyes lifted to grey so their shape can be read. Not the character\'s colours.',
  guides: 'The guide each view was drawn to.',
}
const SHOW_ORDER: readonly ViewsShow[] = ['views', 'sculptor', 'guides']

/** A live picture belongs to the head ring when its step's words say so (the head ring's steps all name the head). */
const isHeadStep = (label: string) => /\bhead\b|\bhead's\b|portrait on the bust/i.test(label)

/** One ring's views, placed by camera, with the run's files mapped as `ringFiles` gives them. */
function placedViews(character: Character, run: Run, files: readonly RunFile[], show: ViewsShow, ring: Ring): Placed[] {
  const { shown } = viewPictures(files, show)
  const spots = viewPlacement(shown.map(({ view }) => view.view ?? view.path))
  return shown.map(({ view, file }, index) => {
    const place = spots[index]!
    const name = place.camera?.label ?? (view.label || view.view || 'View')
    return { id: place.id, caption: name, azimuth: place.azimuth, elevation: place.elevation, inner: place.inner, onRing: place.camera !== null,
      src: fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: file.path }),
      title: `${ring === 'head' ? 'Head, ' : ''}${ring === 'head' ? name.toLowerCase() : name}${show === 'guides' && file !== view ? ' · guide' : show === 'sculptor' ? ' · for the sculptor' : ''}`,
      subtitle: place.camera ? `${place.azimuth}° round${place.elevation ? `, ${place.elevation}° above` : ', eye level'}` : undefined }
  })
}

/**
 * Views: each drawn view at its camera on a small top-down ring (the front at the bottom, the raised diagonals on the inner ring); a
 * view of no known camera sits in a row under it. A run with a head ring shows it beside the body's ("Body", "Head"), each ring the
 * largest square its half of the space has. The choice at the top shows each camera's view in the character's own colours, the copy
 * the sculptor reads, or the guide it was drawn to, in both rings. A click opens it large.
 */
export function ViewsView({ character, run, live }: { character: Character; run: Run | null; live: LiveState | null }) {
  const open = useOpenPictures()
  const [stored, setShow] = usePluginRemembered(remembered.viewsShow, 'views')
  const rings = useMemo(() => {
    const files = run?.files ?? []
    const head = ringFiles(files, 'head')
    return head.some((file) => file.role === 'view') ? { body: files, head } : { body: files }
  }, [run])
  const has = useMemo(() => {
    const all = Object.values(rings).map((files) => viewPictures(files, isViewsShow(stored) ? stored : 'views').has)
    return { views: all.some((item) => item.views), sculptor: all.some((item) => item.sculptor), guides: all.some((item) => item.guides) }
  }, [rings, stored])
  // a choice this run cannot show falls back to the views themselves
  const show: ViewsShow = isViewsShow(stored) && has[stored] ? stored : 'views'
  const placed = useMemo(() => run
    ? (Object.entries(rings) as [Ring, RunFile[]][]).map(([ring, files]) => ({ ring, items: placedViews(character, run, files, show, ring) }))
    : [], [run, rings, show, character])
  const preview = live?.run?.stage === 'views' && live.preview?.kind === 'image' ? live.preview : null
  const previewRing: Ring = preview && isHeadStep(preview.label) ? 'head' : 'body'
  const count = placed.reduce((sum, { items }) => sum + items.length, 0)
  if (!count && !preview) {
    return <EmptyState icon={Camera} title="No views yet" className="m-4">
      {character.stages.design.picked ? 'Run this stage to draw the design from ten known cameras.' : 'The views are drawn from the design: make the design first.'}
    </EmptyState>
  }
  const shownRings = placed.length ? placed : [{ ring: 'body' as Ring, items: [] }]
  const two = shownRings.length > 1 || previewRing === 'head'
  return <div className="@container/views flex h-full min-h-0 flex-col">
    <div className="flex h-9 shrink-0 items-center gap-2 border-b border-border/70 px-3 text-small">
      <span className="text-muted-foreground">{shownRings.map(({ ring, items }) => `${items.length} ${shownRings.length > 1 ? `${RING_LABELS[ring].toLowerCase()} ` : ''}views`).join(' · ')}</span>
      <span className="flex-1" />
      <span className="hidden truncate text-muted-foreground @[40rem]/views:inline">{SHOW_HELP[show]}</span>
      <Tabs ariaLabel="What to show of each view" variant="segmented" value={show} onChange={setShow}
        items={SHOW_ORDER.map((id) => ({ id, label: <span title={has[id] ? SHOW_HELP[id] : 'This run kept none'}>{VIEWS_SHOW_LABELS[id]}</span>, disabled: !has[id] }))} />
    </div>
    {/* each ring is the largest square its share of the space has, so every view shows whole at any window size; two rings sit side by side, or one above the other when the space is narrow */}
    <div className="flex min-h-0 flex-1 flex-wrap content-start justify-center gap-3 overflow-auto p-3 [container-type:size]">
      {(two && shownRings.length === 1 ? [...shownRings, { ring: 'head' as Ring, items: [] }] : shownRings).map(({ ring, items }) =>
        <RingOf key={ring} label={two ? RING_LABELS[ring] : null} items={items} half={two} onOpen={(item) => open(items, items.indexOf(item))}
          preview={preview && previewRing === ring ? { src: previewUrl(preview.url), label: preview.label } : null} />)}
    </div>
  </div>
}

function RingOf({ label, items, half, onOpen, preview }: { label: string | null; items: Placed[]; half: boolean; onOpen: (item: Placed) => void; preview: { src: string; label: string } | null }) {
  const ring = items.filter((item) => item.onRing)
  const off = items.filter((item) => !item.onRing)
  // one ring takes the whole space; two take half the width each, or the whole width each when that is the larger square (a narrow, tall space)
  const size = half ? 'w-[max(min(50cqw_-_0.75rem,100cqh_-_2rem),min(100cqw,50cqh_-_2rem))]' : 'w-[min(100cqw,100cqh)]'
  return <section aria-label={label ?? 'Views'} className={cn('flex shrink-0 flex-col', size, 'min-w-80')}>
    {label ? <h3 className="mb-1 text-small font-medium text-muted-foreground">{label}</h3> : null}
    <div className="relative aspect-square w-full">
      <svg viewBox="0 0 100 100" aria-hidden className="absolute top-1/2 left-1/2 size-[12%] -translate-x-1/2 -translate-y-1/2 text-muted-foreground">
        <circle cx="50" cy="50" r="40" fill="none" stroke="currentColor" strokeOpacity="0.35" strokeDasharray="2 3" />
        <ellipse cx="50" cy="50" rx="9" ry="6" fill="currentColor" fillOpacity="0.35" />
        <text x="50" y="96" textAnchor="middle" fontSize="8" fill="currentColor">front</text>
        <circle cx="50" cy="50" r="22" fill="none" stroke="currentColor" strokeOpacity="0.2" strokeDasharray="1 3" />
        {ring.map((item) => {
          const at = spot(item.azimuth, item.inner ? 22 : 40)
          return <circle key={item.id} cx={at.x} cy={at.y} r={item.elevation ? 3 : 3.5} fill={item.elevation ? 'none' : 'currentColor'} stroke="currentColor" />
        })}
      </svg>
      {preview
        ? <figure className="absolute top-0 right-0 z-10 overflow-hidden rounded-md border border-sky-500/70 bg-card shadow" style={{ width: `${LIVE_TILE}%` }}>
          <img src={preview.src} alt={preview.label} className="aspect-square w-full object-contain" />
          <figcaption className="absolute top-1 left-1 inline-flex items-center gap-1 rounded bg-sky-600 px-1 py-0.5 text-[9px] font-medium text-white"><Radio className="size-2.5" />Live</figcaption>
        </figure>
        : null}
      {ring.map((item) => {
        const at = spot(item.azimuth, item.inner ? INNER : RING)
        return <button key={item.id} type="button" onClick={() => onOpen(item)} title={`${item.title} (${item.subtitle}): open large`}
          style={{ left: `${at.x}%`, top: `${at.y}%`, width: `${item.inner ? INNER_TILE : TILE}%` }}
          className="absolute -translate-x-1/2 -translate-y-1/2 overflow-hidden rounded-md border border-border bg-card shadow-sm transition-colors hover:border-primary">
          <img src={item.src} alt={item.title} loading="lazy" draggable={false} className="aspect-square w-full bg-muted/40 object-contain" />
          <span className="block px-1 py-0.5 text-center text-[10px] leading-tight text-muted-foreground">{item.caption}</span>
        </button>
      })}
    </div>
    {off.length
      ? <div className="mt-3 flex flex-wrap gap-2">
        {off.map((item) => <button key={item.id} type="button" onClick={() => onOpen(item)} title={`${item.title}: open large`}
          className="w-32 overflow-hidden rounded-md border border-border bg-card hover:border-primary">
          <img src={item.src} alt={item.title} loading="lazy" draggable={false} className="aspect-square w-full bg-muted/40 object-contain" />
          <span className="block truncate px-1 py-0.5 text-[10px] text-muted-foreground">{item.title}</span>
        </button>)}
      </div>
      : null}
  </section>
}
