import { useEffect, useImperativeHandle, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent, type Ref } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Progress } from '~/components/ui/progress'
import { cn } from '~/lib/utils'
import { ViewerEngine } from './engine'
import type { Viewer3DHandle, Viewer3DProps, ViewerStatus } from './types'
import { splitAt } from './viewer-math'

/**
 * The shared 3D view: layers of GLB files (or named nodes of one), each with its look and opacity, a grow that raises the ordered
 * layers into view in turn, a compare split between two layers, a glTF clip and face shapes, orbit/pan/zoom, preset views and a
 * double-click fit. It draws on demand (`ViewerEngine`); the compare handle moves the DOM and the engine while dragged and reports
 * the split once, on release. The only things it draws itself are the loading bars and the errors; the page draws the controls.
 */
export function Viewer3D({ layers, grow, compare, clip, morphs, preset, lighting, onStatus, onCompareSplit, className, ref }: Viewer3DProps & { ref?: Ref<Viewer3DHandle> }) {
  const host = useRef<HTMLDivElement>(null)
  const engine = useRef<ViewerEngine | null>(null)
  const onStatusRef = useRef(onStatus)
  onStatusRef.current = onStatus
  const [status, setStatus] = useState<Pick<ViewerStatus, 'loading' | 'errors'>>({ loading: [], errors: [] })
  const [unsupported, setUnsupported] = useState(false)

  useEffect(() => {
    const element = host.current
    if (!element) return
    let made: ViewerEngine
    try {
      made = new ViewerEngine(element, (next) => {
        setStatus({ loading: next.loading, errors: next.errors })
        onStatusRef.current?.(next)
      })
    } catch {
      setUnsupported(true)
      return
    }
    engine.current = made
    return () => {
      made.dispose()
      engine.current = null
    }
  }, [])

  useImperativeHandle(ref, () => ({
    capture: () => engine.current ? engine.current.capture() : Promise.reject(new Error('The 3D view is not available.')),
    fit: () => engine.current?.fit(),
  }), [])

  // each prop reaches the engine only when its value changes (a parent's new array of the same layers redraws nothing)
  const layersKey = JSON.stringify(layers)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const shownLayers = useMemo(() => layers, [layersKey])
  useEffect(() => { engine.current?.setLayers(shownLayers) }, [shownLayers])
  const growKey = grow ? `${grow.order.join('\n')}|${grow.t}` : ''
  useEffect(() => { engine.current?.setGrow(grow ?? null) }, [growKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const compareKey = compare ? `${compare.left}\n${compare.right}\n${compare.split}` : ''
  useEffect(() => { engine.current?.setCompare(compare ?? null) }, [compareKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const clipKey = clip ? `${clip.name}\n${clip.playing}\n${clip.time ?? ''}` : ''
  useEffect(() => { engine.current?.setClip(clip ?? null) }, [clipKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const morphsKey = JSON.stringify(morphs ?? {})
  useEffect(() => { engine.current?.setMorphs(morphs) }, [morphsKey]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { engine.current?.setPreset(preset) }, [preset])
  useEffect(() => { engine.current?.setLighting(lighting) }, [lighting])

  // the compare handle: pointer moves touch the DOM and the engine only
  const handle = useRef<HTMLDivElement>(null)
  const dragging = useRef<number | null>(null)
  const onHandleDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    dragging.current = compare?.split ?? 0.5
  }
  const onHandleMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (dragging.current === null || !host.current) return
    const rect = host.current.getBoundingClientRect()
    const split = splitAt(event.clientX, rect.left, rect.width)
    dragging.current = split
    if (handle.current) handle.current.style.left = `${split * 100}%`
    engine.current?.setSplit(split)
  }
  const onHandleUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const split = dragging.current
    if (split === null) return
    dragging.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    onCompareSplit?.(split)
  }

  const labelOf = (id: string) => layers.find((layer) => layer.id === id)?.label ?? id
  return <div className={cn('relative isolate h-full min-h-0 w-full overflow-hidden bg-[radial-gradient(ellipse_at_50%_40%,_var(--color-card)_0%,_var(--background)_72%)]', className)}>
    <div ref={host} className="absolute inset-0 cursor-grab active:cursor-grabbing" />
    {compare ? <div ref={handle} role="separator" aria-orientation="vertical" aria-label={`Split between ${labelOf(compare.left)} and ${labelOf(compare.right)}`}
      aria-valuenow={Math.round(compare.split * 100)} aria-valuemin={0} aria-valuemax={100}
      onPointerDown={onHandleDown} onPointerMove={onHandleMove} onPointerUp={onHandleUp} onPointerCancel={onHandleUp}
      className="absolute inset-y-0 z-10 w-4 -translate-x-1/2 cursor-ew-resize touch-none" style={{ left: `${compare.split * 100}%` }}>
      <div className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-foreground/70 shadow" />
      <div className="absolute left-1/2 top-1/2 h-8 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-border bg-background shadow" />
    </div> : null}
    {unsupported ? <div className="absolute inset-0 grid place-items-center p-4 text-center text-small text-muted-foreground">
      The 3D view needs WebGL, which this browser does not provide.
    </div> : null}
    {status.loading.length || status.errors.length ? <div className="pointer-events-none absolute inset-x-2 bottom-2 z-10 flex flex-col gap-1">
      {status.loading.map((item) => <div key={item.id} role="status" className="flex items-center gap-2 rounded-md bg-background/80 px-2 py-1 text-[11px] text-muted-foreground backdrop-blur">
        <span className="shrink-0">Loading {labelOf(item.id)}{item.fraction === null ? '' : ` · ${Math.round(item.fraction * 100)}%`}</span>
        <Progress fraction={item.fraction} size="xs" label={`Loading ${labelOf(item.id)}`} className="min-w-0 flex-1" />
      </div>)}
      {status.errors.map((item) => <ErrorLine key={item.id} variant="inline" message={`${labelOf(item.id)}: ${item.message}`}
        className="pointer-events-auto rounded-md bg-background/80 px-2 py-1 text-[11px] backdrop-blur" />)}
    </div> : null}
  </div>
}
