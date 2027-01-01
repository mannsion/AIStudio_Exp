import { Box, Columns2, Eye, EyeOff, Maximize, Pause, Play, Radio, Sprout } from 'lucide-react'
import { lazy, memo, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { Viewer3DHandle, Viewer3DProps, ViewerLayer, ViewerLighting, ViewerPreset, ViewerStatus } from '~/components/viewer3d'
import { EmptyState } from '~/components/ui/empty-state'
import { usePluginRememberedJson } from '~/lib/plugins/host/context'
import { cn } from '~/lib/utils'
import { STAGE_LABELS, type Character, type LayerId, type LiveState, type Run, type StageId } from '../../contracts/types'
import {
  comparePair, defaultOpacity, defaultShading, defaultVisible, filesOf, growOrder, isPaintedStage, LAYER_LABELS, layerSources, lookOf, type Shading, SHADING_LABELS, shadings,
} from '../../domain/view'
import { fileUrl } from '../api'
import { remembered } from '../paths'
import { previewUrl } from '../queries'
import { ToggleChip } from '~/components/ui/badge'
import { useOpenPictures } from './pictures'

const Viewer3D = lazy(() => import('~/components/viewer3d').then((module) => ({ default: module.Viewer3D })))

const PRESETS: { id: ViewerPreset; label: string }[] = [
  { id: 'front', label: 'Front' }, { id: 'threeQuarter', label: '¾' }, { id: 'side', label: 'Side' }, { id: 'back', label: 'Back' },
]
const LIGHTINGS: { id: ViewerLighting; label: string }[] = [
  { id: 'studio', label: 'Studio' }, { id: 'dramatic', label: 'Dramatic' }, { id: 'daylight', label: 'Daylight' }, { id: 'flat', label: 'Flat' },
]

/** The remembered view: the camera preset, lighting rig, and the shading chosen for the painted stages and for the others. */
type ViewerChoice = { shading: Shading | null; painted?: Shading | null; preset: ViewerPreset; lighting?: ViewerLighting }
const VIEWER_DEFAULT: ViewerChoice = { shading: null, painted: null, preset: 'front', lighting: 'studio' }
const isChoice = (value: unknown): value is ViewerChoice => typeof value === 'object' && value !== null && 'shading' in value && 'preset' in value

type LayerState = { visible: boolean; opacity: number }

/** Each layer's tint in clay, so the tissues read apart. */
const TINT: Partial<Record<LayerId, string>> = { mold: '#9aa3ad', skeleton: '#f2e6c9', bones: '#ede3cc', muscles: '#b5524a', fat: '#e8c36a', hair: '#5b4636' }

/** Layers draw in this order, inside out, so transparency reads right. */
const DRAW_ORDER: LayerId[] = ['skeleton', 'bones', 'muscles', 'fat', 'skin', 'paint', 'hair', 'character', 'mold']

/** A run file's address for the viewer: a named node of a shared GLB keeps its `#node=<name>` after the file's URL. */
function meshUrl(ref: { characterId: string; stage: StageId; runId: string; path: string }): string {
  const at = ref.path.indexOf('#')
  return at < 0 ? fileUrl(ref) : `${fileUrl({ ...ref, path: ref.path.slice(0, at) })}${ref.path.slice(at)}`
}

const BUTTON = 'inline-flex h-6 shrink-0 items-center gap-1 rounded px-1.5 text-[11px] outline-none hover:bg-accent focus-visible:ring-2 focus-visible:ring-ring/50 aria-pressed:bg-accent aria-pressed:text-foreground text-muted-foreground'

/** A grow that plays: bones, then muscle, then fat, then skin rise in turn over a few seconds; the scrubber holds it anywhere. */
function useGrow(seconds = 6) {
  const [t, setT] = useState(1)
  const [playing, setPlaying] = useState(false)
  const from = useRef({ at: 0, t: 0 })
  useEffect(() => {
    if (!playing) return
    let frame = 0
    from.current = { at: performance.now(), t: t >= 1 ? 0 : t }
    const tick = (now: number) => {
      const next = Math.min(1, from.current.t + (now - from.current.at) / 1000 / seconds)
      setT(next)
      if (next >= 1) { setPlaying(false); return }
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
    // starts from where it is when play is pressed
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, seconds])
  return { t, playing, setT, setPlaying }
}

/**
 * Every stage from the sculpt on: the 3D view of the stage's run with the layers that exist (each shown or hidden, with its opacity),
 * the shadings it has files for, view presets, Compare (mold against skin), Grow, and at the rig stage its clips and face shapes. A
 * mesh the working step streams stands in for its layer with a Live tag; a streamed picture shows over the view.
 */
export const MeshView = memo(function MeshView({ character, stage, run, live, showLook = true }: { character: Character; stage: StageId; run: Run | null; live: LiveState | null; showLook?: boolean }) {
  const open = useOpenPictures()
  const [choice, setChoice] = usePluginRememberedJson<ViewerChoice>(remembered.viewer, VIEWER_DEFAULT, isChoice)
  // the files decide the layers; a progress tick of the same run changes nothing here
  const filesKey = JSON.stringify([run?.id, run?.files.map((file) => file.path), Object.values(character.stages).map((state) => state.picked)])
  const sources = useMemo(() => layerSources(character, stage, run), [filesKey, stage]) // eslint-disable-line react-hooks/exhaustive-deps
  // the user's own layer choices, kept until another stage or run is shown; the rest follow the files (a working run's layers show as they come)
  const layersKey = `${stage}:${run?.id ?? ''}`
  const [own, setOwn] = useState<{ key: string; layers: Partial<Record<LayerId, Partial<LayerState>>> }>({ key: layersKey, layers: {} })
  if (own.key !== layersKey) setOwn({ key: layersKey, layers: {} })
  const layers = useMemo(() => {
    const visible = defaultVisible(sources, stage)
    return Object.fromEntries(sources.map((source) => [source.layer, { visible: visible.has(source.layer), opacity: defaultOpacity(stage, source.layer), ...own.layers[source.layer] }])) as Partial<Record<LayerId, LayerState>>
  }, [sources, own.layers, stage])
  const available = useMemo(() => shadings(run, sources), [sources, run?.id]) // eslint-disable-line react-hooks/exhaustive-deps
  // the painted stages keep their own choice, so looking at a skin in clay never turns the painted character grey
  const painted = isPaintedStage(stage)
  const wanted = (painted ? choice.painted : choice.shading) ?? defaultShading(stage)
  const shading = available.includes(wanted) ? wanted : 'clay'
  const pair = comparePair(sources)
  const order = growOrder(sources)
  const [comparing, setComparing] = useState(false)
  const split = useRef(0.5)
  const viewer = useRef<Viewer3DHandle | null>(null)
  const grow = useGrow()
  const [growing, setGrowing] = useState(false)
  const [status, setStatus] = useState<ViewerStatus | null>(null)
  const [clip, setClip] = useState<{ name: string; playing: boolean } | null>(null)
  const [morphs, setMorphs] = useState<Record<string, number>>({})
  const preview = live?.run?.stage === stage ? live.preview : null
  const meshPreview = preview?.kind === 'mesh' ? preview : null
  // a failed run's look shows too: what it made before it failed
  const look = showLook ? lookOf(run) : null

  const viewerLayers = useMemo<ViewerLayer[]>(() => {
    const out: ViewerLayer[] = []
    const heat = shading === 'deviation' || shading === 'trust' ? filesOf(run, shading).find((file) => file.kind === 'mesh') : undefined
    for (const source of sources) {
      const own = layers[source.layer] ?? { visible: false, opacity: 1 }
      const replaced = meshPreview && meshPreview.layer === source.layer
      const onHeat = heat && source.layer === 'skin' && run
      out.push({
        id: source.layer, label: source.label,
        url: onHeat ? meshUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: heat.path })
          : meshUrl({ characterId: character.id, stage: source.stage, runId: source.runId, path: source.path }),
        visible: own.visible && !replaced, opacity: own.opacity,
        shading: onHeat ? 'vertex' : shading === 'color' ? 'color' : 'clay',
        ...shading === 'clay' && TINT[source.layer] ? { tint: TINT[source.layer] } : {},
      })
    }
    out.sort((a, b) => DRAW_ORDER.indexOf(a.id as LayerId) - DRAW_ORDER.indexOf(b.id as LayerId))
    if (meshPreview) out.push({ id: `live:${meshPreview.seq}`, label: meshPreview.label, url: previewUrl(meshPreview.url), visible: true, opacity: 1, shading: 'clay', tint: '#7dc4f0' })
    return out
  }, [sources, layers, shading, meshPreview, run, character.id])

  const compare = useMemo<Viewer3DProps['compare']>(() => comparing && pair ? { left: pair.left, right: pair.right, split: split.current } : null, [comparing, pair?.left, pair?.right]) // eslint-disable-line react-hooks/exhaustive-deps
  const growProp = useMemo<Viewer3DProps['grow']>(() => growing && order.length ? { order, t: grow.t } : null, [growing, order.join(), grow.t]) // eslint-disable-line react-hooks/exhaustive-deps
  const clipProp = useMemo<Viewer3DProps['clip']>(() => clip, [clip])
  const onStatus = useCallback((next: ViewerStatus) => setStatus(next), [])
  // a motion run's file ends with the clip it added: it is chosen and playing when the run is shown, once
  const played = useRef('')
  const added = stage === 'motion' && run?.status === 'done' ? status?.clips.at(-1) ?? null : null
  useEffect(() => {
    if (!added || !run || played.current === run.id) return
    played.current = run.id
    setClip({ name: added, playing: true })
  }, [added, run])
  const onSplit = useCallback((value: number) => { split.current = value }, [])
  const setLayer = (layer: LayerId, patch: Partial<LayerState>) => setOwn((last) => ({ ...last, layers: { ...last.layers, [layer]: { ...last.layers[layer], ...patch } } }))

  if (!sources.length && !meshPreview) {
    const upstreamMissing = stage !== 'sculpt' && !character.stages.sculpt.picked
    return <EmptyState icon={Box} title={`No ${STAGE_LABELS[stage].toLowerCase()} yet`} className="m-4">
      {stage === 'sculpt'
        ? 'Run this stage to sculpt the views in 3D. Or bring in a sculpt you already have (the toolbar\'s Bring in a sculpt…).'
        : stage === 'motion' ? (character.stages.rig.picked ? 'Run this stage with words (or a video): the motion model makes the motion and the rigged character plays it.' : 'Motion moves a rigged character: make the rig first.')
        : upstreamMissing ? 'This stage grows from the sculpt: make the sculpt or bring one in first.' : `Run this stage to make the ${STAGE_LABELS[stage].toLowerCase()}.`}
    </EmptyState>
  }
  const loading = status?.loading.filter((item) => item.fraction === null || item.fraction < 1) ?? []
  return <div className="flex h-full min-h-0 flex-col">
    <div className="flex min-h-8 shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-border/70 px-2 py-1">
      <div role="group" aria-label="Layers" className="flex flex-wrap items-center gap-1">
        {sources.map((source) => {
          const own = layers[source.layer] ?? { visible: false, opacity: 1 }
          return <span key={source.layer} className={cn('inline-flex items-center gap-1 rounded-md border px-1 py-0.5', own.visible ? 'border-border bg-background' : 'border-transparent bg-muted/40')}
            title={`${source.label}, from the ${STAGE_LABELS[source.stage].toLowerCase()} stage`}>
            <button type="button" aria-pressed={own.visible} onClick={() => setLayer(source.layer, { visible: !own.visible })} className="inline-flex items-center gap-1 text-[11px]"
              aria-label={`${own.visible ? 'Hide' : 'Show'} ${source.label}`}>
              {own.visible ? <Eye className="size-3" /> : <EyeOff className="size-3 text-muted-foreground" />}{LAYER_LABELS[source.layer]}
            </button>
            {own.visible
              ? <input type="range" min={0} max={1} step={0.05} value={own.opacity} aria-label={`${source.label} opacity`} title={`Opacity ${Math.round(own.opacity * 100)}%`}
                onChange={(event) => setLayer(source.layer, { opacity: Number(event.target.value) })} className="h-1 w-12 accent-primary" />
              : null}
          </span>
        })}
      </div>
      {available.length ? <div role="group" aria-label="Shading" className="flex items-center gap-0.5">
        {available.map((item) => <button key={item} type="button" aria-pressed={shading === item} onClick={() => setChoice(painted ? { ...choice, painted: item } : { ...choice, shading: item })} className={BUTTON}
          title={item === 'deviation' ? 'How far the skin is from the sculpt, as heat' : item === 'trust' ? 'Where the sculpt was trusted (followed) and where the body held the skin, as heat' : undefined}>{SHADING_LABELS[item]}</button>)}
      </div> : null}
      <div role="group" aria-label="View" className="flex items-center gap-0.5">
        {PRESETS.map((item) => <button key={item.id} type="button" aria-pressed={choice.preset === item.id} onClick={() => setChoice({ ...choice, preset: item.id })} className={BUTTON}>{item.label}</button>)}
        <button type="button" onClick={() => viewer.current?.fit()} title="Frame what is shown (or double-click the view)" aria-label="Frame the view" className={BUTTON}><Maximize className="size-3" /></button>
      </div>
      <div role="group" aria-label="Lighting" className="flex items-center gap-0.5">
        {LIGHTINGS.map((item) => <button key={item.id} type="button" aria-pressed={(choice.lighting ?? 'studio') === item.id} onClick={() => setChoice({ ...choice, lighting: item.id })} className={BUTTON}>{item.label}</button>)}
      </div>
      <span className="flex-1" />
      {pair ? <ToggleChip active={comparing} onClick={() => setComparing(!comparing)} title="The mold against the skin, split across the view: drag the handle"><Columns2 className="size-3" />Compare</ToggleChip> : null}
      {order.length > 1
        ? <span className="inline-flex items-center gap-1.5">
          <ToggleChip active={growing} onClick={() => { setGrowing(!growing); grow.setPlaying(false) }} title="Grow: bones, then muscle, fat, skin and hair"><Sprout className="size-3" />Grow</ToggleChip>
          {growing ? <>
            <button type="button" onClick={() => grow.setPlaying(!grow.playing)} aria-label={grow.playing ? 'Pause' : 'Play'} className={BUTTON}>
              {grow.playing ? <Pause className="size-3" /> : <Play className="size-3" />}
            </button>
            <input type="range" min={0} max={1} step={0.01} value={grow.t} aria-label="Grow position" onChange={(event) => { grow.setPlaying(false); grow.setT(Number(event.target.value)) }} className="h-1 w-28 accent-primary" />
          </> : null}
        </span>
        : null}
    </div>
    <div className="relative min-h-0 flex-1">
      <Suspense fallback={<p className="grid h-full place-items-center text-small text-muted-foreground">3D view is loading…</p>}>
        <Viewer3D ref={viewer} layers={viewerLayers} preset={choice.preset} lighting={choice.lighting ?? 'studio'} compare={compare} grow={growProp} clip={clipProp} morphs={morphs}
          onStatus={onStatus} onCompareSplit={onSplit} className="absolute inset-0" />
      </Suspense>
      <div className="pointer-events-none absolute top-2 left-2 flex flex-col items-start gap-1">
        {meshPreview ? <span className="inline-flex items-center gap-1 rounded bg-sky-600 px-1.5 py-0.5 text-[10px] font-medium text-white"><Radio className="size-3" />Live · {meshPreview.label}</span> : null}
        {loading.map((item) => <span key={item.id} className="rounded bg-background/80 px-1.5 py-0.5 text-[10px] text-muted-foreground tabular-nums">
          Loading {LAYER_LABELS[item.id as LayerId] ?? item.id}{item.fraction !== null ? ` ${Math.round(item.fraction * 100)}%` : '…'}
        </span>)}
        {status?.errors.map((item) => <span key={item.id} className="rounded bg-destructive/90 px-1.5 py-0.5 text-[10px] text-white">{LAYER_LABELS[item.id as LayerId] ?? item.id}: {item.message}</span>)}
      </div>
      {status?.triangles ? <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-background/70 px-1.5 py-0.5 text-[10px] text-muted-foreground tabular-nums">{status.triangles.toLocaleString()} triangles</span> : null}
      <div className="absolute top-2 right-2 flex flex-col items-end gap-2">
        {preview?.kind === 'image'
          ? <figure className="relative w-48 overflow-hidden rounded-md border border-sky-500/70 bg-card shadow">
            <img src={previewUrl(preview.url)} alt={preview.label} className="w-full object-contain" />
            <figcaption className="absolute top-1 left-1 inline-flex items-center gap-1 rounded bg-sky-600 px-1 py-0.5 text-[9px] font-medium text-white"><Radio className="size-2.5" />Live · {preview.label}</figcaption>
          </figure>
          : null}
        {look && run
          ? <button type="button" title="The stage's look: the same picture Bit and the tests see. Open large"
            onClick={() => open([{ src: fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: look.path }), title: `${STAGE_LABELS[run.stage]} look` }])}
            className="w-28 overflow-hidden rounded-md border border-border bg-card shadow-sm hover:border-primary">
            <img src={fileUrl({ characterId: character.id, stage: run.stage, runId: run.id, path: look.path })} alt="" className="w-full object-contain" />
            <span className="block px-1 py-0.5 text-left text-[10px] text-muted-foreground">Look</span>
          </button>
          : null}
      </div>
      {(stage === 'rig' || stage === 'motion') && status && (status.clips.length || status.morphs.length)
        ? <RigPanel status={status} clip={clip} setClip={setClip} morphs={morphs} setMorphs={setMorphs} />
        : null}
    </div>
  </div>
})

/** The face shapes (52 on a full rig): searchable, the moved ones first, in a list that scrolls on its own. */
function MorphList({ names, morphs, setMorphs }: { names: string[]; morphs: Record<string, number>; setMorphs: (next: Record<string, number>) => void }) {
  const [filter, setFilter] = useState('')
  const needle = filter.trim().toLowerCase()
  const moved = Object.values(morphs).filter((value) => value > 0).length
  const shown = names.filter((name) => !needle || name.toLowerCase().includes(needle))
    .sort((a, b) => Number((morphs[b] ?? 0) > 0) - Number((morphs[a] ?? 0) > 0))
  return <section className="flex min-h-0 flex-col">
    <div className="mb-1 flex items-center gap-2">
      <h3 className="flex-1 text-[11px] font-medium">Face shapes <span className="font-normal text-muted-foreground">{names.length}{moved ? ` · ${moved} moved` : ''}</span></h3>
      {moved ? <button type="button" onClick={() => setMorphs({})} className="text-[10px] text-muted-foreground hover:text-foreground">Reset</button> : null}
    </div>
    <input type="search" value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Find a shape (jaw, blink, smile…)" aria-label="Find a face shape"
      className="mb-1 h-6 w-full rounded border border-input bg-background px-1.5 text-[11px] outline-none focus-visible:border-ring" />
    <ul className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
      {shown.map((name) => <li key={name} className="grid grid-cols-[1fr_5rem] items-center gap-2">
        <span className={cn('truncate text-[10px]', (morphs[name] ?? 0) > 0 && 'font-medium')} title={name}>{name}</span>
        <input type="range" min={0} max={1} step={0.01} value={morphs[name] ?? 0} aria-label={name}
          onChange={(event) => setMorphs({ ...morphs, [name]: Number(event.target.value) })} className="h-1 accent-primary" />
      </li>)}
      {!shown.length ? <li className="text-[10px] text-muted-foreground">No shape matches.</li> : null}
    </ul>
  </section>
}

/** The rig's test clips and face shapes, as the viewer reported them. */
function RigPanel({ status, clip, setClip, morphs, setMorphs }: {
  status: ViewerStatus; clip: { name: string; playing: boolean } | null; setClip: (clip: { name: string; playing: boolean } | null) => void
  morphs: Record<string, number>; setMorphs: (next: Record<string, number>) => void
}) {
  return <aside className={cn('absolute right-2 bottom-2 flex w-64 flex-col gap-2 overflow-hidden rounded-md border border-border bg-popover/95 p-2 text-small shadow',
    status.morphs.length ? 'h-[min(60%,26rem)]' : 'max-h-[60%]')}>
    {status.clips.length ? <section className="max-h-32 shrink-0 overflow-y-auto">
      <h3 className="mb-1 text-[11px] font-medium">Motion</h3>
      <ul className="space-y-0.5">
        {status.clips.map((name) => {
          const on = clip?.name === name && clip.playing
          return <li key={name}><button type="button" onClick={() => setClip(on ? { name, playing: false } : { name, playing: true })}
            className="flex w-full items-center gap-1.5 rounded px-1 py-0.5 text-left text-[11px] hover:bg-accent">
            {on ? <Pause className="size-3" /> : <Play className="size-3" />}<span className="truncate">{name}</span>
          </button></li>
        })}
      </ul>
      {clip ? <button type="button" onClick={() => setClip(null)} className="mt-1 text-[10px] text-muted-foreground hover:text-foreground">Back to the rest pose</button> : null}
    </section> : null}
    {status.morphs.length ? <MorphList names={status.morphs} morphs={morphs} setMorphs={setMorphs} /> : null}
  </aside>
}
