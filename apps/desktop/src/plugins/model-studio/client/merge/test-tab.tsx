import * as Dialog from '@radix-ui/react-dialog'
import { useQueryClient } from '@tanstack/react-query'
import { Activity, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { errorMessage } from '~/lib/format'
import type { MergeExperiment, MergeRecipe, MergeRender, MergeTestColumn, MergeTestPrompt, MergeTestSetup, MergeWeights } from '../../contracts/merge'
import { architectureView } from '../../domain/merge/architectures'
import { operationsOf, updateOperation } from '../../domain/merge/graph'
import { cancelMergeRender, deleteMergeRenders, mergeRenderUrl, rateMergeRender, renderMergeTests, setMergeTests, setMergeView, type MergeExperimentView } from './api'
import { refreshMerge, useRecipeEditor } from './hooks'
import { boardColumns, TestBoard } from './test-board'
import { TracePanel } from './trace-panel'

type Tests = MergeExperiment['tests']

/**
 * Where "Take these weights" from a render lands in a recipe: on the operation in focus (the selected one, else the result,
 * else the last), the curve of the input the render's source feeds (1 keeps that model's weights in a cell, 0 leaves them out),
 * or, for a candidate's render or a source that is no input there, that operation's own α grid. Null without an operation.
 */
function takeSpot(recipe: MergeRecipe, selected: string | null, render: MergeRender) {
  const operations = operationsOf(recipe.model)
  const op = operations.find((operation) => operation.id === selected)
    ?? operations.find((operation) => 'output' in recipe.model && recipe.model.output === operation.id) ?? operations[operations.length - 1]
  if (!op) return null
  const source = render.column.kind === 'source' ? render.column.id : null
  const input = source ? op.inputs.findIndex((item) => item.ref === source) : -1
  const name = op.label || op.id
  return { op, input, where: input >= 0 ? `the curve of input ${source} on ${name}` : `the α grid of ${name}` }
}

/**
 * The Test tab: the experiment's test board, wired to the server. Prompt, sampling and column edits show at once and are saved in
 * order; a render request waits for the edits before it. A render's Activations action (or the T key) opens its trace in a large
 * side sheet; "Take these weights" there lands on the operation in focus (`takeSpot`, undoable), "Show on the weight matrix" opens Build
 * with the trace laid over the matrix.
 */
export function TestTab({ view }: { view: MergeExperimentView }) {
  const { experiment, renders } = view
  const id = experiment.id
  const queryClient = useQueryClient()
  const editor = useRecipeEditor(id)
  const [error, setError] = useState<string | null>(null)
  const [tracing, setTracing] = useState<{ render: string; column: MergeTestColumn } | null>(null)

  // edits are shown from a local copy until the saves in flight are done and the server's copy has come back
  const [overlay, setOverlay] = useState<Tests | null>(null)
  const inflight = useRef(0)
  const chain = useRef<Promise<unknown>>(Promise.resolve())
  useEffect(() => { if (inflight.current === 0) setOverlay(null) }, [experiment.tests])
  const tests = overlay ?? experiment.tests
  const testsRef = useRef(tests)
  testsRef.current = tests

  /** Runs after everything queued before it (edits and renders keep their order). */
  const queue = useCallback(<T,>(work: () => Promise<T>): Promise<T> => {
    const next = chain.current.catch(() => undefined).then(work)
    chain.current = next
    return next
  }, [])
  const guard = useCallback((work: Promise<unknown>) => { work.then(() => setError(null), (cause: unknown) => setError(errorMessage(cause))).finally(() => refreshMerge(queryClient)) }, [queryClient])

  const saveTests = useCallback((next: Tests) => {
    testsRef.current = next
    setOverlay(next)
    inflight.current += 1
    guard(queue(() => setMergeTests({ data: { id, prompts: next.prompts, setup: next.setup, columns: next.columns } })).finally(() => { inflight.current -= 1 }))
  }, [id, guard, queue])

  const board = useMemo(() => ({ ...experiment, tests }), [experiment, tests])
  const promptIdsOf = (render: MergeRender) => testsRef.current.prompts.filter((prompt) => prompt.prompt === render.prompt && prompt.seed === render.seed).map((prompt) => prompt.id)

  const archView = useMemo(() => experiment.architecture ? architectureView(experiment.architecture, 'model', experiment.blocks.model ?? []) : null, [experiment.architecture, experiment.blocks.model])

  const takeWeights = (render: MergeRender, weights: MergeWeights) => {
    editor.update((recipe) => {
      const spot = takeSpot(recipe, editor.selected, render)
      if (!spot) throw new Error('The model component has no operation to take the weights into. Merge it in Build first.')
      const { op, input } = spot
      return {
        ...recipe,
        model: input >= 0
          ? updateOperation(recipe.model, op.id, { inputs: op.inputs.map((item, at) => at === input ? { ...item, weights } : item) })
          : updateOperation(recipe.model, op.id, { weights }),
      }
    }, 'Take weights from activations')
  }
  const showOnMatrix = (render: MergeRender, maskId: string | null, baseline: string | null) => {
    const source = render.column.kind === 'source' ? render.column.id : null
    guard(setMergeView({ data: { id, view: { ...experiment.view, tab: 'build', overlay: { analysis: null, metric: maskId ? 'region' : 'activation', source, trace: render.id, mask: maskId, baseline: maskId ? null : baseline } } } }))
  }

  const traced = tracing ? renders.find((item) => item.id === tracing.render) ?? null : null
  const tracedCol = tracing ? boardColumns(experiment, [tracing.column])[0] ?? null : null

  return <div className="flex h-full min-h-0 flex-col" data-merge="tab:test">
    <ErrorLine message={error} variant="banner" onClear={() => setError(null)} className="mx-4 mt-3" />
    <TestBoard experiment={board} renders={renders}
      imageUrl={(render, thumb) => mergeRenderUrl(id, render, thumb)}
      onRender={(columns, prompts) => guard(queue(() => renderMergeTests({ data: { id, columns, prompts: prompts.map((prompt) => prompt.id) } })))}
      onRerender={(render) => guard(queue(async () => {
        await deleteMergeRenders({ data: { id, renders: [render.id] } })
        await renderMergeTests({ data: { id, columns: [render.column], prompts: promptIdsOf(render) } })
      }))}
      onCancel={(render) => guard(cancelMergeRender({ data: { id, render } }))}
      onRate={(render, score) => guard(rateMergeRender({ data: { id, render, score } }))}
      onDelete={(render) => guard(deleteMergeRenders({ data: { id, renders: [render] } }))}
      onActivations={archView ? (render, column) => setTracing({ render: render.id, column }) : undefined}
      onColumnsChange={(columns: MergeTestColumn[]) => saveTests({ ...testsRef.current, columns })}
      onPromptsChange={(prompts: MergeTestPrompt[], setup: MergeTestSetup) => saveTests({ ...testsRef.current, prompts, setup })} />

    <Dialog.Root open={tracing !== null} onOpenChange={(open) => { if (!open) setTracing(null) }}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40" />
        <Dialog.Content aria-describedby={undefined} className="fixed inset-y-0 right-0 z-50 flex w-[min(1180px,96vw)] flex-col border-l border-border bg-background shadow-2xl outline-none">
          <div className="flex shrink-0 items-center gap-2 border-b border-border px-4 py-2.5">
            <Activity className="size-4 text-muted-foreground" />
            <Dialog.Title className="min-w-0 flex-1 truncate font-serif text-ui font-semibold">Activations{tracedCol ? ` · ${tracedCol.title}` : ''}</Dialog.Title>
            <Dialog.Close asChild><Button type="button" variant="ghost" size="icon-sm" aria-label="Close the activations"><X className="size-4" /></Button></Dialog.Close>
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto" data-merge={traced ? `trace:${traced.id}` : undefined}>
            {traced && archView ? <TracePanel experiment={experiment} render={traced} renders={renders} view={archView}
              takeWhere={editor.recipe ? takeSpot(editor.recipe, editor.selected, traced)?.where ?? null : null}
              onTakeWeights={(weights) => takeWeights(traced, weights)} onShowOnMatrix={(mask, baseline) => showOnMatrix(traced, mask, baseline)} /> : null}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  </div>
}

