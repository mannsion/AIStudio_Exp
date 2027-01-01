import { useEffect, useMemo, useRef, useState } from 'react'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { FORGE_BLOCKS, FORGE_MODULES } from '~/plugins/model-studio/contracts/types'
import { moduleKey, push, type Trace } from '~/plugins/model-studio/domain/trace'
import { heat, stretch } from './levels'

/** Blocks and steps picked on the weight flow (inclusive). */
export type FlowSelection = { block0: number; block1: number; step0: number; step1: number }

const ROW = 18
const LABEL = 46
const MODULE_LABEL: Record<string, string> = { 'attn.to_q': 'q', 'attn.to_k': 'k', 'attn.to_v': 'v', 'attn.to_out.0': 'out', 'img_mlp.gate_up': 'mlp in', 'img_mlp.out': 'mlp out' }

/**
 * The weight flow of one LoRA: a row per module (q, k, v, out, mlp in, mlp out), a column per block (0…31), each cell the
 * LoRA's relative push ‖ΔY‖/‖Y‖ there over the picked steps, as heat with stretched levels (levels.ts), so where it works
 * hardest stands out. Below, one bar per step: click or drag it to pick steps. Dragging the grid picks blocks.
 */
export function WeightFlow({ trace, lora, selection, onSelect }: {
  trace: Trace; lora: number; selection: FlowSelection | null; onSelect: (selection: FlowSelection | null) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const stepBar = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(480)
  const [hover, setHover] = useState<string | null>(null)
  // the drag's anchor and the last cell reported: the pointer moves far more often than the cell changes
  const anchor = useRef(0)
  const lastCell = useRef(-1)
  const hoverText = useRef<string | null>(null)
  const showHover = (text: string | null) => { if (hoverText.current !== text) { hoverText.current = text; setHover(text) } }
  const { steps } = trace.header
  const step0 = selection?.step0 ?? 0, step1 = selection?.step1 ?? steps - 1
  const index = useMemo(() => {
    const found = new Map<string, number>()
    trace.header.loras[lora].modules.forEach((module, m) => found.set(moduleKey(module.block, module.name), m))
    return found
  }, [trace, lora])
  // cell values: the mean push over the picked steps; and each step's total, for the step bars
  const { cells, perStep } = useMemo(() => {
    const values = new Float32Array(FORGE_MODULES.length * FORGE_BLOCKS).fill(NaN)
    const totals = new Float32Array(steps)
    for (let block = 0; block < FORGE_BLOCKS; block++) {
      FORGE_MODULES.forEach((name, row) => {
        const m = index.get(moduleKey(block, name))
        if (m === undefined) return
        let sum = 0
        for (let step = 0; step < steps; step++) {
          const value = push(trace, lora, m, step)
          totals[step] += value
          if (step >= step0 && step <= step1) sum += value
        }
        values[row * FORGE_BLOCKS + block] = sum / (step1 - step0 + 1)
      })
    }
    return { cells: values, perStep: totals }
  }, [trace, lora, index, steps, step0, step1])
  const peak = useMemo(() => cells.reduce((top, value) => (Number.isFinite(value) ? Math.max(top, value) : top), 0), [cells])
  const height = FORGE_MODULES.length * ROW

  useEffect(() => {
    const element = box.current
    if (!element) return
    const observer = new ResizeObserver(() => setWidth(Math.max(160, element.clientWidth - LABEL)))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const element = canvas.current
    const context = element?.getContext('2d')
    if (!element || !context) return
    const ratio = window.devicePixelRatio || 1
    element.width = Math.round(width * ratio)
    element.height = Math.round(height * ratio)
    context.setTransform(ratio, 0, 0, ratio, 0, 0)
    context.clearRect(0, 0, width, height)
    const level = stretch(cells)
    const cell = width / FORGE_BLOCKS
    for (let row = 0; row < FORGE_MODULES.length; row++) {
      for (let block = 0; block < FORGE_BLOCKS; block++) {
        const value = cells[row * FORGE_BLOCKS + block]
        if (!Number.isFinite(value)) { context.fillStyle = 'rgb(128 128 128 / 0.08)' }
        else { const [r, g, b] = heat(level(value)); context.fillStyle = `rgb(${r} ${g} ${b})` }
        context.fillRect(block * cell + 0.5, row * ROW + 0.5, cell - 1, ROW - 1)
      }
    }
    if (selection) {
      context.strokeStyle = 'rgb(255 255 255 / 0.95)'
      context.lineWidth = 1.5
      context.strokeRect(selection.block0 * cell + 0.75, 0.75, (selection.block1 - selection.block0 + 1) * cell - 1.5, height - 1.5)
    }
  }, [cells, width, height, selection])

  const blockAt = (clientX: number) => {
    const rect = canvas.current!.getBoundingClientRect()
    return Math.min(FORGE_BLOCKS - 1, Math.max(0, Math.floor(((clientX - rect.left) / rect.width) * FORGE_BLOCKS)))
  }
  const rowAt = (clientY: number) => {
    const rect = canvas.current!.getBoundingClientRect()
    return Math.min(FORGE_MODULES.length - 1, Math.max(0, Math.floor((clientY - rect.top) / ROW)))
  }
  const pickBlocks = (a: number, b: number) => onSelect({ block0: Math.min(a, b), block1: Math.max(a, b), step0, step1 })
  const pickSteps = (a: number, b: number) => onSelect({ block0: selection?.block0 ?? 0, block1: selection?.block1 ?? FORGE_BLOCKS - 1, step0: Math.min(a, b), step1: Math.max(a, b) })
  const stepMax = Math.max(1e-12, ...perStep)
  const stepAt = (clientX: number) => {
    const rect = stepBar.current!.getBoundingClientRect()
    return Math.min(steps - 1, Math.max(0, Math.floor(((clientX - rect.left - LABEL) / Math.max(1, rect.width - LABEL)) * steps)))
  }
  const hoverStep = (step: number) => showHover(`step ${step}: ${(perStep[step] * 100).toFixed(1)}% total push`)

  const blockDrag = usePointerDrag({
    onStart: (event) => { const block = blockAt(event.clientX); anchor.current = block; lastCell.current = block; pickBlocks(block, block) },
    onMove: ({ x }) => { const block = blockAt(x); if (block !== lastCell.current) { lastCell.current = block; pickBlocks(anchor.current, block) } },
  })
  const stepDrag = usePointerDrag({
    onStart: (event) => { const step = stepAt(event.clientX); anchor.current = step; lastCell.current = step; pickSteps(step, step) },
    onMove: ({ x }) => { const step = stepAt(x); hoverStep(step); if (step !== lastCell.current) { lastCell.current = step; pickSteps(anchor.current, step) } },
  })

  return <div ref={box} className="relative w-full select-none">
    <div className="flex">
      <div className="shrink-0 text-[10px] leading-[18px] text-muted-foreground" style={{ width: LABEL }}>
        {FORGE_MODULES.map((name) => <div key={name} className="truncate pr-1 text-right">{MODULE_LABEL[name] ?? name}</div>)}
      </div>
      <canvas ref={canvas} style={{ width, height }} className="block cursor-crosshair touch-none rounded-sm"
        onPointerDown={blockDrag.onPointerDown}
        onPointerMove={(event) => {
          const block = blockAt(event.clientX), row = rowAt(event.clientY)
          const value = cells[row * FORGE_BLOCKS + block]
          showHover(`block ${block} · ${MODULE_LABEL[FORGE_MODULES[row]] ?? FORGE_MODULES[row]}: ${Number.isFinite(value) ? `${(value * 100).toFixed(2)}% push` : 'not in this LoRA'}`)
        }}
        onPointerLeave={() => showHover(null)} onDoubleClick={() => onSelect(null)} />
    </div>
    <div className="flex text-[9px] text-muted-foreground tabular-nums" style={{ paddingLeft: LABEL }}>
      {Array.from({ length: FORGE_BLOCKS / 4 }, (_, i) => <span key={i} style={{ width: `${(4 / FORGE_BLOCKS) * 100}%` }}>{i * 4}</span>)}
    </div>
    <div ref={stepBar} className="mt-1 flex touch-none items-end gap-px" style={{ paddingLeft: LABEL }} aria-label="Push per step: click or drag to pick steps"
      onPointerDown={stepDrag.onPointerDown} onPointerMove={(event) => hoverStep(stepAt(event.clientX))} onPointerLeave={() => showHover(null)}>
      {Array.from(perStep, (value, step) => <button key={step} type="button" aria-label={`Step ${step}`} aria-pressed={step >= step0 && step <= step1}
        onClick={(event) => { if (event.detail === 0) pickSteps(step, step) }}
        className="flex h-6 flex-1 items-end rounded-sm bg-muted/40 outline-none focus-visible:ring-1 focus-visible:ring-ring">
        <span className={step >= step0 && step <= step1 ? 'block w-full rounded-sm bg-orange-400' : 'block w-full rounded-sm bg-muted-foreground/40'} style={{ height: `${Math.max(8, (value / stepMax) * 100)}%` }} />
      </button>)}
    </div>
    <p className="mt-0.5 h-4 truncate text-[10px] text-muted-foreground" role="status">
      {hover ?? `Peak ${(peak * 100).toFixed(2)}% push. Brighter = harder, relative to this LoRA. Drag blocks, click steps, double-click clears.`}
    </p>
  </div>
}
