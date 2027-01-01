import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Eraser, LoaderCircle, Paintbrush, ScanSearch, SquareDashed, Trash2, Wand2, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Tip } from '~/components/ui/tooltip'
import { errorMessage } from '~/lib/format'
import { withTabSession } from '~/lib/session/tab-session'
import { cn } from '~/lib/utils'
import type { MergeMask, MergeRender } from '~/plugins/model-studio/contracts/merge'
import { deleteMergeMask, drawMergeMask, segmentMergeRender } from './api-trace'
import { refreshMerge } from './hooks'

/**
 * Picking a region of the picture: draw it (brush, eraser, box) or ask for it by words ("Find…": SAM 3 outlines it). A region
 * is a mask the trace is read against: the blocks that work inside it and not outside it are the blocks that make it.
 */

export type RegionTool = 'brush' | 'box' | 'eraser'
const DRAW_WIDTH = 256
const INK = '#22d3ee'

/** A mask's picture file. */
export const mergeMaskUrl = (experiment: string, render: string, mask: string) =>
  withTabSession(`/api/studio/merge/${encodeURIComponent(experiment)}/masks/${encodeURIComponent(render)}/${encodeURIComponent(mask)}`)

/** A mask file's pixels (shrunk to at most 256 wide), once loaded; the domain turns them into a grid. */
export function useMaskPixels(url: string | null): ImageData | null {
  const [pixels, setPixels] = useState<ImageData | null>(null)
  useEffect(() => {
    setPixels(null)
    if (!url) return
    let alive = true
    const image = new Image()
    image.onload = () => {
      if (!alive) return
      const scale = Math.min(1, DRAW_WIDTH / Math.max(1, image.naturalWidth))
      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale))
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale))
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) return
      context.drawImage(image, 0, 0, canvas.width, canvas.height)
      setPixels(context.getImageData(0, 0, canvas.width, canvas.height))
    }
    image.src = url
    return () => { alive = false }
  }, [url])
  return pixels
}

/** The chosen region tinted over the picture (white in the mask = inside). */
export function MaskTint({ pixels, className }: { pixels: ImageData | null; className?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context || !pixels) return
    const image = context.createImageData(pixels.width, pixels.height)
    for (let i = 0; i < pixels.width * pixels.height; i++) {
      const luminance = (pixels.data[i * 4] + pixels.data[i * 4 + 1] + pixels.data[i * 4 + 2]) / 3
      const inside = (luminance * pixels.data[i * 4 + 3]) / 255 / 255
      image.data[i * 4] = 34; image.data[i * 4 + 1] = 211; image.data[i * 4 + 2] = 238
      image.data[i * 4 + 3] = Math.round(inside * 110)
    }
    element.width = pixels.width; element.height = pixels.height
    context.putImageData(image, 0, 0)
  }, [pixels])
  return pixels ? <canvas ref={canvas} aria-hidden className={className} /> : null
}

export type RegionDraw = {
  tool: RegionTool
  setTool(tool: RegionTool): void
  brush: number
  setBrush(size: number): void
  canvas: React.RefObject<HTMLCanvasElement | null>
  width: number
  height: number
  /** something is drawn */
  ink: boolean
  clear(): void
  /** the drawn region as a black and white PNG (base64, no prefix), or null when nothing is drawn */
  toPng(): string | null
  down(event: ReactPointerEvent<HTMLCanvasElement>): void
  move(event: ReactPointerEvent<HTMLCanvasElement>): void
  up(): void
}

/** The drawing state shared by the picture's drawing layer and the toolbar. `aspect` is the picture's width over its height. */
export function useRegionDraw(aspect: number): RegionDraw {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [tool, setTool] = useState<RegionTool>('brush')
  const [brush, setBrush] = useState(0.06)
  const [ink, setInk] = useState(false)
  const height = Math.max(1, Math.round(DRAW_WIDTH / (aspect || 1)))
  const gesture = useRef<{ x: number; y: number; snapshot: ImageData | null } | null>(null)

  const point = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    return { x: ((event.clientX - rect.left) / Math.max(1, rect.width)) * DRAW_WIDTH, y: ((event.clientY - rect.top) / Math.max(1, rect.height)) * height }
  }
  const stroke = (context: CanvasRenderingContext2D, from: { x: number; y: number }, to: { x: number; y: number }) => {
    context.globalCompositeOperation = tool === 'eraser' ? 'destination-out' : 'source-over'
    context.strokeStyle = INK; context.fillStyle = INK
    context.lineWidth = brush * DRAW_WIDTH; context.lineCap = 'round'; context.lineJoin = 'round'
    context.beginPath(); context.moveTo(from.x, from.y); context.lineTo(to.x, to.y); context.stroke()
  }
  const down = useCallback((event: ReactPointerEvent<HTMLCanvasElement>) => {
    const context = event.currentTarget.getContext('2d', { willReadFrequently: true })
    if (!context) return
    event.currentTarget.setPointerCapture(event.pointerId)
    const at = point(event)
    gesture.current = { ...at, snapshot: tool === 'box' ? context.getImageData(0, 0, DRAW_WIDTH, height) : null }
    if (tool !== 'box') { stroke(context, at, at); if (tool === 'brush') setInk(true) }
  }, [tool, brush, height])
  const move = useCallback((event: ReactPointerEvent<HTMLCanvasElement>) => {
    const start = gesture.current
    const context = event.currentTarget.getContext('2d')
    if (!start || !context) return
    const at = point(event)
    if (tool === 'box' && start.snapshot) {
      context.globalCompositeOperation = 'source-over'
      context.putImageData(start.snapshot, 0, 0)
      context.fillStyle = INK
      context.fillRect(Math.min(start.x, at.x), Math.min(start.y, at.y), Math.abs(at.x - start.x), Math.abs(at.y - start.y))
      setInk(true)
    } else {
      stroke(context, { x: start.x, y: start.y }, at)
      gesture.current = { ...at, snapshot: null }
    }
  }, [tool, brush, height])
  const up = useCallback(() => { gesture.current = null }, [])
  const clear = useCallback(() => {
    const context = canvas.current?.getContext('2d')
    context?.clearRect(0, 0, DRAW_WIDTH, height)
    setInk(false)
  }, [height])
  const toPng = useCallback(() => {
    const source = canvas.current?.getContext('2d', { willReadFrequently: true })
    if (!source) return null
    const drawn = source.getImageData(0, 0, DRAW_WIDTH, height)
    const out = document.createElement('canvas')
    out.width = DRAW_WIDTH; out.height = height
    const context = out.getContext('2d')
    if (!context) return null
    const image = context.createImageData(DRAW_WIDTH, height)
    let any = false
    for (let i = 0; i < DRAW_WIDTH * height; i++) {
      const inside = drawn.data[i * 4 + 3] > 40
      any ||= inside
      const value = inside ? 255 : 0
      image.data[i * 4] = value; image.data[i * 4 + 1] = value; image.data[i * 4 + 2] = value; image.data[i * 4 + 3] = 255
    }
    if (!any) return null
    context.putImageData(image, 0, 0)
    return out.toDataURL('image/png').replace(/^data:image\/png;base64,/, '')
  }, [height])

  return { tool, setTool, brush, setBrush, canvas, width: DRAW_WIDTH, height, ink, clear, toPng, down, move, up }
}

/** The drawing layer over the picture. Pointer events only while a tool is on (`active`), so the picture stays clickable otherwise. */
export function RegionCanvas({ draw, active, className }: { draw: RegionDraw; active: boolean; className?: string }) {
  return <canvas ref={draw.canvas} width={draw.width} height={draw.height} aria-label="Draw a region" data-merge="region"
    className={cn('opacity-60', active ? 'cursor-crosshair touch-none' : 'pointer-events-none', className)}
    onPointerDown={active ? draw.down : undefined} onPointerMove={active ? draw.move : undefined} onPointerUp={active ? draw.up : undefined} onPointerCancel={active ? draw.up : undefined} />
}

const TOOLS: { id: RegionTool; label: string; key: string; icon: typeof Paintbrush }[] = [
  { id: 'brush', label: 'Brush', key: 'B', icon: Paintbrush },
  { id: 'box', label: 'Box', key: 'X', icon: SquareDashed },
  { id: 'eraser', label: 'Eraser', key: 'E', icon: Eraser },
]

/**
 * The region toolbar and the list of regions: draw (brush, box, eraser, then Save region), or "Find…" a phrase (SAM 3 outlines
 * it), then pick a region to read the trace against it. Keys B, X and E pick the tool, Esc clears the drawing.
 */
export function RegionTools({ experiment, render, masks, draw, selected, onSelect }: {
  experiment: string; render: MergeRender; masks: MergeMask[]; draw: RegionDraw; selected: string | null; onSelect(mask: string | null): void
}) {
  const queryClient = useQueryClient()
  const [phrase, setPhrase] = useState('')
  const save = useMutation({
    mutationFn: async () => {
      const png = draw.toPng()
      if (!png) throw new Error('Draw a region first.')
      return drawMergeMask({ data: { id: experiment, render: render.id, png } }) as Promise<{ id?: string } | MergeMask | void>
    },
    onSuccess: (mask) => { draw.clear(); refreshMerge(queryClient); if (mask && typeof mask === 'object' && 'id' in mask && mask.id) onSelect(mask.id) },
  })
  const find = useMutation({
    mutationFn: async () => segmentMergeRender({ data: { id: experiment, render: render.id, phrase: phrase.trim() } }) as Promise<{ id?: string } | MergeMask | void>,
    onSuccess: (mask) => { setPhrase(''); refreshMerge(queryClient); if (mask && typeof mask === 'object' && 'id' in mask && mask.id) onSelect(mask.id) },
  })
  const remove = useMutation({
    mutationFn: async (mask: string) => deleteMergeMask({ data: { id: experiment, render: render.id, mask } }),
    onSuccess: (_, mask) => { if (selected === mask) onSelect(null); refreshMerge(queryClient) },
  })

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return
      if (event.ctrlKey || event.metaKey || event.altKey) return
      const tool = TOOLS.find((item) => item.key.toLowerCase() === event.key.toLowerCase())
      if (tool) { draw.setTool(tool.id); return }
      if (event.key === 'Escape' && draw.ink) draw.clear()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [draw])

  const error = save.error ?? find.error ?? remove.error
  return <div className="space-y-2" data-merge="region">
    <div className="flex flex-wrap items-center gap-2">
      <div role="radiogroup" aria-label="Drawing tool" className="inline-flex gap-0.5 rounded-md border border-border bg-muted/40 p-0.5">
        {TOOLS.map((item) => <Tip key={item.id} label={item.label} keys={item.key}>
          <button type="button" role="radio" aria-checked={draw.tool === item.id} aria-label={item.label} onClick={() => draw.setTool(item.id)}
            className={cn('grid size-7 place-items-center rounded transition-colors duration-150', draw.tool === item.id ? 'bg-background text-foreground shadow-xs' : 'text-muted-foreground hover:text-foreground')}>
            <item.icon className="size-3.5" />
          </button>
        </Tip>)}
      </div>
      <label className="flex items-center gap-1.5 text-small text-muted-foreground">Size
        <input type="range" min={0.015} max={0.16} step={0.005} value={draw.brush} onChange={(event) => draw.setBrush(Number(event.target.value))} aria-label="Brush size" className="w-20 accent-primary" disabled={draw.tool === 'box'} />
      </label>
      <div className="ml-auto flex items-center gap-1.5">
        <Button size="xs" variant="ghost" disabled={!draw.ink} onClick={draw.clear}><Trash2 className="size-3" />Clear</Button>
        <Button size="xs" disabled={!draw.ink || save.isPending} onClick={() => save.mutate()}>{save.isPending ? <LoaderCircle className="size-3 animate-spin" /> : null}Save region</Button>
      </div>
    </div>
    <form className="flex items-center gap-1.5" onSubmit={(event) => { event.preventDefault(); if (phrase.trim()) find.mutate() }}>
      <div className="relative min-w-0 flex-1">
        <ScanSearch className="pointer-events-none absolute left-2 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
        <Input value={phrase} onChange={(event) => setPhrase(event.target.value)} placeholder="Find… the face, the sword, the sky" aria-label="Find a region by words" className="h-8 pl-7 text-small" disabled={find.isPending} />
      </div>
      <Button size="sm" type="submit" variant="secondary" disabled={!phrase.trim() || find.isPending}>{find.isPending ? <LoaderCircle className="size-3.5 animate-spin" /> : <Wand2 className="size-3.5" />}Find</Button>
    </form>
    {error ? <p className="text-small text-destructive">{errorMessage(error)}</p> : null}
    {masks.length ? <ul className="flex flex-wrap gap-1.5" aria-label="Regions">
      {masks.map((mask) => <li key={mask.id} className={cn('inline-flex items-center overflow-hidden rounded-full border text-small transition-colors duration-150', selected === mask.id ? 'border-primary bg-primary/10 text-foreground' : 'border-border text-muted-foreground hover:text-foreground')}>
        <button type="button" onClick={() => onSelect(selected === mask.id ? null : mask.id)} aria-pressed={selected === mask.id} className="inline-flex items-center gap-1 py-0.5 pl-2 pr-1.5">
          {mask.source === 'sam' ? <ScanSearch className="size-3" /> : <Paintbrush className="size-3" />}
          <span className="max-w-40 truncate">{mask.phrase || 'drawn region'}</span>
        </button>
        <button type="button" onClick={() => remove.mutate(mask.id)} aria-label={`Delete ${mask.phrase || 'region'}`} className="py-0.5 pl-0.5 pr-1.5 hover:text-destructive"><X className="size-3" /></button>
      </li>)}
    </ul> : <p className="text-small text-muted-foreground">Draw on the picture, or say what to find. A region shows the blocks that make it.</p>}
  </div>
}
