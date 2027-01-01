import { Layers, X } from 'lucide-react'
import { type DragEvent, useRef, useState } from 'react'
import { decodeAgentAttachmentDrag, isAgentAttachmentDrag } from '~/components/agent-chat/drag-payload'
import { LoraChip } from '~/components/models/lora-chip'
import { Tip } from '~/components/ui/tooltip'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { cn } from '~/lib/utils'
import { FORGE_BLOCKS, type RackLora } from '~/plugins/model-studio/contracts/types'
import { loraColor, loraKey } from './colors'
import type { ShelfLora } from './shelf-api'

export const STRENGTH_MIN = -1
export const STRENGTH_MAX = 2
const round = (value: number, step: number) => Math.round(value / step) * step
const clamp = (value: number) => Math.min(STRENGTH_MAX, Math.max(STRENGTH_MIN, value))

/** A new rack entry for a shelf LoRA. */
export const rackEntry = (lora: Pick<ShelfLora, 'lora' | 'sha256' | 'name'>): RackLora => ({ lora: lora.lora, sha256: lora.sha256, name: lora.name, strength: 1, muted: false, blocks: null, components: null })

const pctOf = (value: number) => ((value - STRENGTH_MIN) / (STRENGTH_MAX - STRENGTH_MIN)) * 100

/** Strength −1…2: drag the track; hold Shift for fine mode (a tenth of the speed, 0.01 steps); double-click resets to 1. The thumb follows the pointer through the DOM; the value is committed on release. */
function Fader({ value, color, label, forge, onCommit }: { value: number; color: string; label: string; forge: string; onCommit: (value: number) => void }) {
  const track = useRef<HTMLDivElement>(null)
  const fill = useRef<HTMLSpanElement>(null)
  const thumb = useRef<HTMLSpanElement>(null)
  const readout = useRef<HTMLSpanElement>(null)
  const drag = useRef({ width: 1, from: 0, now: 0 })
  // writes a value onto the drawing without rendering: the pointer moves far more often than React should
  const show = (next: number) => {
    const pct = pctOf(next), one = pctOf(1)
    if (fill.current) { fill.current.style.left = `${Math.min(pct, one)}%`; fill.current.style.width = `${Math.abs(pct - one)}%` }
    if (thumb.current) thumb.current.style.left = `${pct}%`
    if (readout.current) readout.current.textContent = next.toFixed(2)
    track.current?.setAttribute('aria-valuenow', String(next))
  }
  const pointer = usePointerDrag({
    onStart: (event) => {
      const rect = track.current!.getBoundingClientRect()
      // a press on the track jumps there; with Shift it grips the thumb where it is
      const from = event.shiftKey ? value : clamp(round(STRENGTH_MIN + ((event.clientX - rect.left) / rect.width) * (STRENGTH_MAX - STRENGTH_MIN), 0.05))
      drag.current = { width: rect.width || 1, from, now: from }
      show(from)
    },
    onMove: ({ dx }, event) => {
      const { width, from } = drag.current
      const span = ((dx / width) * (STRENGTH_MAX - STRENGTH_MIN))
      drag.current.now = clamp(event.shiftKey ? round(from + span * 0.1, 0.01) : round(from + span, 0.05))
      show(drag.current.now)
    },
    onEnd: (_, { cancelled }) => {
      const next = cancelled ? value : drag.current.now
      show(next)
      if (!cancelled && next !== value) onCommit(next)
    },
  })
  const pct = pctOf(value)
  const one = pctOf(1)
  return <div className="flex items-center gap-2">
    <div ref={track} data-forge={forge} role="slider" tabIndex={0} aria-label={label} aria-valuemin={STRENGTH_MIN} aria-valuemax={STRENGTH_MAX} aria-valuenow={value}
      onPointerDown={pointer.onPointerDown} onDoubleClick={() => onCommit(1)}
      className="relative h-5 w-40 shrink-0 cursor-ew-resize touch-none rounded bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring/40">
      <span className="absolute top-0 h-full w-px bg-border" style={{ left: `${one}%` }} />
      <span ref={fill} className="absolute top-1.5 h-2 rounded-full opacity-80" style={{ left: `${Math.min(pct, one)}%`, width: `${Math.abs(pct - one)}%`, background: color }} />
      <span ref={thumb} className="absolute top-0.5 h-4 w-1.5 -translate-x-1/2 rounded-sm border border-background shadow" style={{ left: `${pct}%`, background: color }} />
    </div>
    <span ref={readout} className="w-9 shrink-0 text-right text-small tabular-nums">{value.toFixed(2)}</span>
  </div>
}

/** 32 cells, one per transformer block, each a bar of its strength (0…2): drag across them to paint, the pointer's height is the value (top 2, middle 1, bottom 0); double-click clears. Painting writes to the DOM; the blocks are committed on release. */
function BlockPainter({ blocks, color, label, forge, onCommit }: { blocks: number[] | null; color: string; label: string; forge: string; onCommit: (blocks: number[] | null) => void }) {
  const box = useRef<HTMLDivElement>(null)
  const cells = useRef<(HTMLSpanElement | null)[]>([])
  const painted = useRef<{ rect: DOMRect | null; values: number[]; dirty: boolean }>({ rect: null, values: [], dirty: false })
  const values = blocks ?? Array.from({ length: FORGE_BLOCKS }, () => 1)
  const draw = (index: number, value: number) => {
    const cell = cells.current[index]
    if (!cell) return
    cell.style.height = `${Math.max(6, (value / 2) * 100)}%`
    cell.style.opacity = String(value === 1 ? 0.45 : 0.95)
    cell.title = `block ${index}: ${value}`
  }
  const paint = (clientX: number, clientY: number, altKey: boolean) => {
    const { rect, values: current } = painted.current
    if (!rect) return
    const cell = Math.min(FORGE_BLOCKS - 1, Math.max(0, Math.floor(((clientX - rect.left) / rect.width) * FORGE_BLOCKS)))
    const value = altKey ? 1 : Math.min(2, Math.max(0, round(2 * (1 - (clientY - rect.top) / rect.height), 0.1)))
    current[cell] = Number(value.toFixed(2))
    painted.current.dirty = true
    draw(cell, current[cell]!)
  }
  const pointer = usePointerDrag({
    onStart: (event) => {
      painted.current = { rect: box.current!.getBoundingClientRect(), values: [...values], dirty: false }
      paint(event.clientX, event.clientY, event.altKey)
    },
    onMove: ({ x, y }, event) => paint(x, y, event.altKey),
    onEnd: (_, { cancelled }) => {
      const { values: current, dirty } = painted.current
      painted.current.rect = null
      if (cancelled || !dirty) { values.forEach((value, index) => draw(index, value)); return }
      onCommit(current.every((value) => value === 1) ? null : current)
    },
  })
  return <div ref={box} data-forge={forge} role="group" aria-label={label}
    onPointerDown={pointer.onPointerDown}
    onDoubleClick={() => onCommit(null)}
    className="flex h-6 w-64 shrink-0 cursor-crosshair touch-none items-end gap-px rounded bg-muted p-px">
    {values.map((value, index) => <span key={index} ref={(element) => { cells.current[index] = element }} title={`block ${index}: ${value}`} className="flex-1 rounded-[1px]" style={{ height: `${Math.max(6, (value / 2) * 100)}%`, background: color, opacity: value === 1 ? 0.45 : 0.95 }} />)}
  </div>
}

/** One LoRA's strip: color, name, strength fader, mute and solo, block painter, switched-off components and trigger chips. */
function Strip({ lora, index, selected, solo, triggers, onChange, onSolo, onRemove, onSelect, onTrigger }: {
  lora: RackLora; index: number; selected: boolean; solo: boolean; triggers: string[]
  onChange: (next: RackLora) => void; onSolo: () => void; onRemove: () => void; onSelect: () => void; onTrigger: (word: string) => void
}) {
  const key = loraKey(lora)
  const color = loraColor(key)
  const off = lora.components ? Object.keys(lora.components).length : 0
  return <li data-forge={`rack:${key}`} onPointerDown={onSelect}
    className={cn('flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border bg-card py-1 pr-2 pl-0 text-small', selected ? 'border-primary/60' : 'border-border', lora.muted && 'opacity-60')}>
    <span aria-hidden className="self-stretch w-1.5 rounded-l-md" style={{ background: color }} />
    <span className="w-4 shrink-0 text-center text-[10px] text-muted-foreground tabular-nums">{index < 9 ? index + 1 : ''}</span>
    <span className="w-36 min-w-0 shrink-0"><LoraChip name={lora.name} title={lora.lora} /></span>
    <Fader value={lora.strength} color={color} label={`${lora.name} strength`} forge={`rack:${key}:strength`} onCommit={(strength) => onChange({ ...lora, strength })} />
    <div role="group" aria-label="Mute and solo" className="flex h-5 overflow-hidden rounded border border-border [&>*+*]:border-l [&>*+*]:border-border">
      <Tip label={lora.muted ? 'Unmute' : 'Mute'}><button type="button" aria-label={`Mute ${lora.name}`} aria-pressed={lora.muted} onClick={() => onChange({ ...lora, muted: !lora.muted })} className={cn('w-5 text-[10px] font-semibold text-muted-foreground hover:bg-accent', lora.muted && 'bg-amber-500/20 text-amber-700 dark:text-amber-300')}>M</button></Tip>
      <Tip label="Solo: mute every other LoRA"><button type="button" aria-label={`Solo ${lora.name}`} aria-pressed={solo} onClick={onSolo} className={cn('w-5 text-[10px] font-semibold text-muted-foreground hover:bg-accent', solo && 'bg-primary/20 text-primary')}>S</button></Tip>
    </div>
    <BlockPainter blocks={lora.blocks} color={color} label={`${lora.name} block strengths`} forge={`rack:${key}:blocks`} onCommit={(blocks) => onChange({ ...lora, blocks })} />
    {off ? <Tip label="Components switched off in some modules (from a trace or an ablation). Click to switch them all on again.">
      <button type="button" onClick={() => onChange({ ...lora, components: null })} className="flex items-center gap-1 rounded bg-primary/10 px-1.5 py-0.5 text-[10px] text-primary"><Layers className="size-3" />{off} modules masked<X className="size-3" /></button>
    </Tip> : null}
    <span className="flex min-w-0 flex-wrap gap-1">{triggers.slice(0, 4).map((word) => <button key={word} type="button" title="Add to the concept" onClick={() => onTrigger(word)} className="rounded border border-border px-1 text-[10px] text-muted-foreground hover:border-primary/50 hover:text-foreground">{word}</button>)}</span>
    <Tip label="Take it off the rack"><button type="button" aria-label={`Remove ${lora.name}`} onClick={onRemove} className="ml-auto grid size-5 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-foreground"><X className="size-3.5" /></button></Tip>
  </li>
}

/** The rack: one strip per LoRA, always on top; a shelf card or a forge-lora attachment dropped here joins it. */
export function Rack({ rack, shelf, selected, max, onChange, onAdd, onSelect, onTrigger }: {
  rack: readonly RackLora[]; shelf: readonly ShelfLora[]; selected: number; max: number
  onChange: (rack: RackLora[]) => void; onAdd: (lora: ShelfLora) => void; onSelect: (index: number) => void; onTrigger: (word: string) => void
}) {
  const [over, setOver] = useState(false)
  const triggersOf = (lora: RackLora) => shelf.find((item) => (item.sha256 && item.sha256 === lora.sha256) || item.lora === lora.lora)?.triggers ?? []
  function drop(event: DragEvent) {
    setOver(false)
    if (!isAgentAttachmentDrag(event)) return
    event.preventDefault()
    for (const item of decodeAgentAttachmentDrag(event.dataTransfer.getData('application/x-aistudio-attachment'))) {
      if (item.kind === 'forge-lora') onAdd({ lora: String(item.lora), sha256: String(item.sha256 ?? ''), name: String(item.name), triggers: [], tags: [], forged: false })
    }
  }
  const unmuted = rack.filter((item) => !item.muted)
  return <section aria-label="Rack" data-forge="rack" onDragOver={(event) => { if (isAgentAttachmentDrag(event)) { event.preventDefault(); setOver(true) } }} onDragLeave={() => setOver(false)} onDrop={drop}
    className={cn('space-y-1 rounded-lg border border-dashed p-1.5', over ? 'border-primary bg-primary/5' : 'border-border')}>
    {rack.length
      ? <ul className="space-y-1">{rack.map((lora, index) => <Strip key={loraKey(lora)} lora={lora} index={index} selected={index === selected} triggers={triggersOf(lora)}
          solo={unmuted.length === 1 && unmuted[0] === lora && rack.length > 1}
          onChange={(next) => onChange(rack.map((item) => item === lora ? next : item))}
          onSolo={() => onChange(soloRack(rack, lora))} onRemove={() => onChange(rack.filter((item) => item !== lora))} onSelect={() => onSelect(index)} onTrigger={onTrigger} />)}</ul>
      : <p className="px-2 py-3 text-center text-small text-muted-foreground">The rack is empty: renders run on the base model. Drag LoRAs here from the shelf.</p>}
    {rack.length ? <p className="px-2 text-[10px] text-muted-foreground">{rack.length} of {max} · strength: drag, Shift for fine, double-click resets · blocks: paint across the cells, double-click clears · keys 1–9 select, ↑/↓ nudge</p> : null}
  </section>
}

/** Solo on a strip mutes every other one; soloing the only unmuted strip unmutes them all. */
export function soloRack(rack: readonly RackLora[], lora: RackLora): RackLora[] {
  const only = rack.filter((item) => !item.muted).length === 1 && !lora.muted
  return rack.map((item) => ({ ...item, muted: only ? false : item !== lora }))
}
