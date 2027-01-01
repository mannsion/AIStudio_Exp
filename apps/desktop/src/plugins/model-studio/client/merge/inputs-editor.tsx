import { ChevronDown, ChevronUp, Spline, X } from 'lucide-react'
import { useState, type KeyboardEvent } from 'react'
import { Button } from '~/components/ui/button'
import { ToggleChip } from '~/components/ui/badge'
import { NumberBox } from '~/components/ui/number-input'
import { Select } from '~/components/ui/select'
import { Tip } from '~/components/ui/tooltip'
import { cn } from '~/lib/utils'
import type { ComponentRecipe, MergeOpInput, MergeOpNode, MergeSource } from '~/plugins/model-studio/contracts/merge'
import type { ArchitectureView } from '~/plugins/model-studio/domain/merge/architectures'
import { setOperation } from '~/plugins/model-studio/domain/merge/graph'
import { emptyWeights } from '~/plugins/model-studio/domain/merge/matrix'
import { methodSpec } from '~/plugins/model-studio/domain/merge/methods'
import { MatrixEditor } from './matrix-editor'
import { Slider } from './method-picker'
import { SourceBadge, formatAlpha } from './theme'

type Graph = Extract<ComponentRecipe, { mode: 'graph' }>

/** Whether `ref` (a source letter or an operation id) is built from the operation `target`, directly or through others. */
export function dependsOn(graph: Graph, ref: string, target: string, seen = new Set<string>()): boolean {
  if (ref === target) return true
  if (seen.has(ref)) return false
  seen.add(ref)
  const node = graph.nodes.find((item) => item.id === ref)
  if (!node) return false
  return node.inputs.some((input) => dependsOn(graph, input.ref, target, seen)) || (node.base !== null && dependsOn(graph, node.base, target, seen))
}

/** The things an input or base of `node` may be: the model sources and every operation that does not already depend on it. */
export function refChoices(graph: Graph, node: MergeOpNode, sources: readonly MergeSource[]): { ref: string; label: string }[] {
  const used = new Set(graph.nodes.flatMap((item) => [...item.inputs.map((input) => input.ref), item.base ?? '']))
  return [
    ...sources.filter((source) => source.feeds === 'model' || used.has(source.id)).map((source) => ({ ref: source.id, label: `${source.id} · ${source.name}` })),
    ...graph.nodes.filter((item) => item.id !== node.id && !dependsOn(graph, item.id, node.id)).map((item) => ({ ref: item.id, label: `${item.label || item.id} (${item.id})` })),
  ]
}

const isSource = (graph: Graph, ref: string) => !graph.nodes.some((node) => node.id === ref)

/** Small chip for a ref: a source badge, or an operation's name. */
export function RefChip({ graph, refId, className }: { graph: Graph; refId: string; className?: string }) {
  if (isSource(graph, refId)) return <SourceBadge id={refId} size="xs" />
  const node = graph.nodes.find((item) => item.id === refId)
  return <span className={cn('inline-flex h-5 max-w-28 items-center truncate rounded bg-muted px-1.5 text-[10px] font-medium', className)}>{node?.label || refId}</span>
}

/**
 * The inputs of one operation: each a source or earlier operation with its weight (0–2) and, on request, its own block ×
 * element curve (a multiplier map that makes this input lead some blocks and fade in others). Reorder with the arrows or
 * Alt+↑/↓, change what feeds a slot with its picker, and choose the base the method measures changes from.
 */
export function InputsEditor({ graph, node, sources, view, onChange }: {
  graph: Graph
  node: MergeOpNode
  sources: readonly MergeSource[]
  view: ArchitectureView | null
  onChange: (graph: Graph) => void
}) {
  const spec = methodSpec(node.method)
  const choices = refChoices(graph, node, sources)
  const [open, setOpen] = useState<number | null>(null)
  const patch = (change: Partial<MergeOpNode>) => onChange(setOperation(graph, node.id, change) as Graph)
  const setInput = (index: number, change: Partial<MergeOpInput>) => patch({ inputs: node.inputs.map((input, at) => at === index ? { ...input, ...change } : input) })
  const move = (index: number, by: -1 | 1) => {
    const to = index + by
    if (to < 0 || to >= node.inputs.length) return
    const inputs = [...node.inputs]
    ;[inputs[index], inputs[to]] = [inputs[to]!, inputs[index]!]
    patch({ inputs })
    setOpen((current) => current === index ? to : current === to ? index : current)
  }
  const remove = (index: number) => { patch({ inputs: node.inputs.filter((_, at) => at !== index) }); setOpen(null) }
  const min = spec?.inputs.min ?? 1
  const max = spec?.inputs.max ?? 8
  const needsBase = spec?.needsBase ?? false
  const rowKey = (event: KeyboardEvent<HTMLLIElement>, index: number) => {
    if (!event.altKey || (event.target as HTMLElement).tagName === 'INPUT') return
    if (event.key === 'ArrowUp') { event.preventDefault(); move(index, -1) }
    else if (event.key === 'ArrowDown') { event.preventDefault(); move(index, 1) }
  }
  const taken = new Set(node.inputs.map((input) => input.ref))

  return <div className="space-y-3">
    {needsBase || node.base !== null
      ? <div data-merge={`input:${node.base ?? 'base'}`} className={cn('space-y-1 rounded-lg border border-dashed p-2', needsBase && node.base === null ? 'border-destructive/60 bg-destructive/5' : 'border-border bg-background/40')}>
        <div className="flex items-center justify-between gap-2">
          <span className="text-small font-medium">Base</span>
          <span className="text-[10px] text-muted-foreground">{needsBase ? 'the model changes are measured from' : 'optional'}</span>
        </div>
        <div className="flex items-center gap-2">
          {node.base ? <RefChip graph={graph} refId={node.base} /> : null}
          <Select aria-label="Base" value={node.base ?? ''} onChange={(event) => patch({ base: event.target.value || null })} className="h-8 flex-1" containerClassName="flex-1">
            <option value="">{needsBase ? 'Choose the base…' : 'None'}</option>
            {choices.map((choice) => <option key={choice.ref} value={choice.ref}>{choice.label}</option>)}
          </Select>
        </div>
      </div>
      : null}

    <div className="flex items-center justify-between">
      <span className="text-small font-medium">Inputs</span>
      <span className={cn('text-[10px] tabular-nums', node.inputs.length < min || node.inputs.length > max ? 'text-destructive' : 'text-muted-foreground')}>
        {node.inputs.length} of {min === max ? min : `${min}–${max}`}
      </span>
    </div>

    <ul className="space-y-1.5">
      {node.inputs.map((input, index) => {
        const curved = input.weights !== null
        const expanded = open === index && curved
        const label = isSource(graph, input.ref) ? `Source ${input.ref}` : graph.nodes.find((item) => item.id === input.ref)?.label ?? input.ref
        return <li key={`${index}:${input.ref}`} data-merge={`input:${input.ref}`} onKeyDown={(event) => rowKey(event, index)}
          className={cn('rounded-lg border bg-background/60 p-2 transition-colors duration-150 focus-within:border-primary/50', expanded ? 'border-primary/40' : 'border-border')}>
          <div className="flex items-center gap-2">
            <RefChip graph={graph} refId={input.ref} />
            <Select aria-label={`Input ${index + 1}`} value={input.ref} onChange={(event) => setInput(index, { ref: event.target.value })} className="h-7 text-small" containerClassName="min-w-0 flex-1">
              {!choices.some((choice) => choice.ref === input.ref) ? <option value={input.ref}>{label}</option> : null}
              {choices.map((choice) => <option key={choice.ref} value={choice.ref}>{choice.label}</option>)}
            </Select>
            <Tip label="Move up (Alt+↑)"><Button variant="ghost" size="icon-sm" className="size-6" aria-label="Move up" disabled={index === 0} onClick={() => move(index, -1)}><ChevronUp className="size-3.5" /></Button></Tip>
            <Tip label="Move down (Alt+↓)"><Button variant="ghost" size="icon-sm" className="size-6" aria-label="Move down" disabled={index === node.inputs.length - 1} onClick={() => move(index, 1)}><ChevronDown className="size-3.5" /></Button></Tip>
            <Tip label="Remove this input"><Button variant="ghost" size="icon-sm" className="size-6" aria-label={`Remove input ${index + 1}`} onClick={() => remove(index)}><X className="size-3.5" /></Button></Tip>
          </div>
          <div className="mt-2 flex items-center gap-2">
            <span className="w-10 shrink-0 text-[10px] text-muted-foreground">weight</span>
            <Slider value={input.weight} min={0} max={2} step={0.05} ariaLabel={`Weight of input ${index + 1}`} onChange={(weight) => setInput(index, { weight })} className="flex-1" />
            <NumberBox value={input.weight} min={0} max={2} step={0.05} ariaLabel={`Weight of input ${index + 1}`} className="w-16 tabular-nums" onCommit={(weight) => setInput(index, { weight })} />
            <Tip label={view ? (curved ? 'Show or hide this input’s curve' : 'Give this input its own weight per block') : 'Add a model first'}>
              <ToggleChip active={curved} disabled={!view} onClick={() => {
                if (!view) return
                if (!curved) { setInput(index, { weights: emptyWeights(view, 1) }); setOpen(index) } else setOpen(expanded ? null : index)
              }}><Spline className="size-2.5" />curve</ToggleChip>
            </Tip>
          </div>
          {expanded && view && input.weights
            ? <div className="mt-2 space-y-2 rounded-md border border-border/70 bg-card/50 p-2">
              <div className="flex items-center justify-between gap-2">
                <p className="text-[11px] text-muted-foreground">Multiplies this input’s weight per block and element: 1 keeps it, 0 silences it, 2 doubles it.</p>
                <Button variant="ghost" size="xs" onClick={() => { setInput(index, { weights: null }); setOpen(null) }}>Remove curve</Button>
              </div>
              <MatrixEditor view={view} weights={input.weights} alphaLabel="× weight" alphaRange={{ min: 0, max: 2 }} mode="multiplier" compact
                onChange={(weights) => setInput(index, { weights })} />
              <p className="text-[10px] tabular-nums text-muted-foreground">Outside every block: × {formatAlpha(input.weights.default)}</p>
            </div>
            : null}
        </li>
      })}
    </ul>

    <Select aria-label="Add an input" value="" disabled={node.inputs.length >= max} onChange={(event) => {
      if (!event.target.value) return
      patch({ inputs: [...node.inputs, { ref: event.target.value, weight: 1, weights: null }] })
    }} className="h-8 border-dashed text-muted-foreground">
      <option value="">{node.inputs.length >= max ? `Takes at most ${max} inputs` : '+ Add an input…'}</option>
      {choices.filter((choice) => !taken.has(choice.ref) || choice.ref === '').map((choice) => <option key={choice.ref} value={choice.ref}>{choice.label}</option>)}
      {choices.filter((choice) => taken.has(choice.ref)).map((choice) => <option key={`again:${choice.ref}`} value={choice.ref}>{choice.label} (again)</option>)}
    </Select>
    {node.inputs.length < min ? <p className="text-[11px] text-destructive">{spec?.label ?? node.method} needs at least {min} {min === 1 ? 'input' : 'inputs'}. You can also drag one onto the node in the graph.</p> : null}
  </div>
}
