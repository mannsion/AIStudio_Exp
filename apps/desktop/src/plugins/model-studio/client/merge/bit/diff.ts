import type { Beat } from '~/components/bit'
import type {
  MergeAnalysis, MergeCandidate, MergeOpNode, MergeOptimization, MergeOutput, MergePlot, MergeRender, MergeSource, MergeTab, MergeWeights,
} from '~/plugins/model-studio/contracts/merge'

/** The part of the experiment the Merge page shows that Bit acts on. */
export type MergeStaged = {
  sources: MergeSource[]
  /** the model component as graph nodes (a single `merge` recipe is one node, `merge`; keep and engine have none) */
  operations: MergeOpNode[]
  /** the graph's output operation (null: none) and the output settings (dtype, preview, device, seed, clamp) */
  output: { node: string | null; settings: MergeOutput | null }
  candidates: MergeCandidate[]
  renders: MergeRender[]
  analyses: MergeAnalysis[]
  plots: MergePlot[]
  optimizations: MergeOptimization[]
  tab: MergeTab
}

/** A part of an experiment change Bit performs (the shared module's `Beat`), one of the kinds below. */
export type MergeBeat = Omit<Beat<MergeStaged>, 'kind'> & (
  | { kind: 'source-added'; source: string; name: string }
  | { kind: 'source-removed'; source: string; name: string }
  | { kind: 'op-added'; node: string; label: string; method: string }
  | { kind: 'op-removed'; node: string; label: string }
  /** a method change (`param` null) or a parameter change (`param` is the first one that differs) */
  | { kind: 'op-changed'; node: string; label: string; method: string; param: string | null }
  /** `slot` is the input's place in the operation, or `base` */
  | { kind: 'edge-connected'; from: string; to: string; slot: string; label: string }
  | { kind: 'edge-removed'; from: string; to: string; slot: string }
  | { kind: 'input-weight'; node: string; ref: string; from: number; to: number }
  /** a weights map painted: the blocks that changed (`input` is the input ref when it is that input's multiplier map) */
  | { kind: 'weights-painted'; node: string; input: string | null; blocks: string[]; rules: boolean }
  | { kind: 'output-changed'; node: string | null }
  | { kind: 'candidate-queued'; ids: string[] }
  | { kind: 'candidate-ready'; candidate: string; name: string }
  | { kind: 'candidate-failed'; candidate: string }
  | { kind: 'render-queued'; ids: string[] }
  | { kind: 'render-finished'; render: string }
  | { kind: 'render-scored'; render: string; score: number }
  | { kind: 'render-failed'; render: string }
  | { kind: 'trace-complete'; render: string }
  | { kind: 'analysis-queued'; analysis: string; name: string }
  | { kind: 'analysis-complete'; analysis: string }
  | { kind: 'analysis-failed'; analysis: string }
  | { kind: 'plot-started'; plot: string; name: string }
  | { kind: 'plot-cell-ready'; plot: string; x: number; y: number }
  | { kind: 'plot-done'; plot: string }
  | { kind: 'plot-failed'; plot: string }
  | { kind: 'optimize-started'; run: string; name: string }
  | { kind: 'trial-scored'; run: string; candidate: string; score: number }
  | { kind: 'best-changed'; run: string; candidate: string }
  | { kind: 'tab-switched'; tab: MergeTab }
  /** a change with nothing to act out (a deletion, a label, a note): it lands as soon as the beats before it did */
  | { kind: 'sync' }
)

const same = (a: unknown, b: unknown): boolean => a === b || JSON.stringify(a) === JSON.stringify(b)
const round3 = (value: number) => Math.round(value * 1000) / 1000
const field = (item: object, key: string): unknown => (item as Record<string, unknown>)[key] ?? null

/** Puts `item` in a list by id: replaced where it is, else appended. */
function upsert<T extends { id: string }>(list: T[], item: T): T[] {
  return list.some((entry) => entry.id === item.id) ? list.map((entry) => entry.id === item.id ? item : entry) : [...list, item]
}
/** Changes the entry `id` of a list; a list without it is left as it is. */
function mapId<T extends { id: string }>(list: T[], id: string, change: (item: T) => T): T[] {
  return list.some((entry) => entry.id === id) ? list.map((entry) => entry.id === id ? change(entry) : entry) : list
}
/** `target`'s `keys` copied onto `item`. */
function copy<T extends object>(item: T, target: T, keys: readonly string[]): T {
  const next = { ...item } as Record<string, unknown>
  for (const key of keys) next[key] = field(target, key)
  return next as T
}

// ---- weights -----------------------------------------------------------------------------

const FLAT: MergeWeights = { default: 1, matrix: {} }

/** What differs between two weights maps: the blocks with a different row, whether the rules differ, whether the default does. */
function weightsDelta(from: MergeWeights | null, to: MergeWeights | null): { blocks: string[]; rules: boolean; fallback: boolean } {
  const a = from ?? FLAT, b = to ?? FLAT
  const blocks = [...new Set([...Object.keys(a.matrix), ...Object.keys(b.matrix)])].filter((block) => !same(a.matrix[block] ?? {}, b.matrix[block] ?? {}))
  return { blocks, rules: !same(a.rules ?? [], b.rules ?? []), fallback: a.default !== b.default }
}

/** The map `progress` of the way from `from` to `to`: every element that differs moves in step, the rest lands at the end. */
function blend(from: MergeWeights | null, to: MergeWeights | null, progress: number): MergeWeights | null {
  if (progress >= 1 || !to) return to
  const a = from ?? FLAT
  const matrix: Record<string, Record<string, number>> = {}
  for (const block of new Set([...Object.keys(a.matrix), ...Object.keys(to.matrix)])) {
    const row: Record<string, number> = {}
    for (const element of new Set([...Object.keys(a.matrix[block] ?? {}), ...Object.keys(to.matrix[block] ?? {})])) {
      const start = a.matrix[block]?.[element], end = to.matrix[block]?.[element]
      if (start === undefined && end === undefined) continue
      row[element] = end === undefined ? start! : round3((start ?? a.default) + (end - (start ?? a.default)) * progress)
    }
    matrix[block] = row
  }
  return { ...a, default: round3(a.default + (to.default - a.default) * progress), matrix, rules: a.rules }
}

// ---- operations --------------------------------------------------------------------------

function mapOp(shown: MergeStaged, id: string, change: (node: MergeOpNode) => MergeOpNode): MergeStaged {
  return shown.operations.some((node) => node.id === id) ? { ...shown, operations: shown.operations.map((node) => node.id === id ? change(node) : node) } : shown
}

/** A new operation as it first shows: its method and values, no wires and a flat map, which the beats after it fill in. */
const bareOp = (node: MergeOpNode): MergeOpNode => ({ ...node, inputs: [], base: null, weights: { default: node.weights.default, matrix: {} } })

function diffOps(a: MergeOpNode[], b: MergeOpNode[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((node) => [node.id, node]))
  const after = new Set(b.map((node) => node.id))
  const ops = new Set([...before.keys(), ...after])
  for (const node of b) {
    const id = node.id, label = node.label
    let now = before.get(id)
    if (!now) {
      beats.push({
        id: `op+:${id}`, kind: 'op-added', node: id, label, method: node.method, budgetMs: 0,
        commit: (shown) => shown.operations.some((entry) => entry.id === id) ? shown : { ...shown, operations: [...shown.operations, bareOp(node)] },
      })
      now = bareOp(node)
    }
    const method = node.method
    const param = Object.keys({ ...now.params, ...node.params }).find((key) => now!.params[key] !== node.params[key]) ?? null
    if (now.method !== method || param !== null) {
      const params = node.params
      beats.push({
        id: `op~:${id}`, kind: 'op-changed', node: id, label, method, param: now.method !== method ? null : param, budgetMs: 1000,
        commit: (shown) => mapOp(shown, id, (entry) => ({ ...entry, method, params })),
      })
    }
    if (now.label !== label || !same(now.position, node.position)) {
      const position = node.position
      beats.push({ id: `op~label:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => mapOp(shown, id, (entry) => ({ ...entry, label, position })) })
    }
    // wires: the base, then the inputs
    if ((now.base ?? null) !== (node.base ?? null)) {
      const base = node.base ?? null
      beats.push(base
        ? { id: `edge+:${id}:base`, kind: 'edge-connected', from: base, to: id, slot: 'base', label: 'base', budgetMs: 800, commit: (shown) => mapOp(shown, id, (entry) => ({ ...entry, base })) }
        : { id: `edge-:${id}:base`, kind: 'edge-removed', from: now.base!, to: id, slot: 'base', budgetMs: 600, commit: (shown) => mapOp(shown, id, (entry) => ({ ...entry, base: null })) })
    }
    const had = new Map(now.inputs.map((input) => [input.ref, input]))
    const has = new Set(node.inputs.map((input) => input.ref))
    for (const input of now.inputs) {
      if (has.has(input.ref)) continue
      const ref = input.ref, slot = String(now.inputs.indexOf(input))
      beats.push({ id: `edge-:${id}:${ref}`, kind: 'edge-removed', from: ref, to: id, slot, budgetMs: 600, commit: (shown) => mapOp(shown, id, (entry) => ({ ...entry, inputs: entry.inputs.filter((item) => item.ref !== ref) })) })
    }
    node.inputs.forEach((input, index) => {
      const ref = input.ref, old = had.get(ref)
      let current = old
      if (!old) {
        beats.push({
          id: `edge+:${id}:${ref}`, kind: 'edge-connected', from: ref, to: id, slot: String(index), label: `${ref} × ${input.weight}`, budgetMs: 800,
          commit: (shown) => mapOp(shown, id, (entry) => entry.inputs.some((item) => item.ref === ref) ? entry : { ...entry, inputs: [...entry.inputs.slice(0, index), { ...input, weights: null }, ...entry.inputs.slice(index)] }),
        })
        current = { ...input, weights: null }
      } else if (old.weight !== input.weight) {
        const start = old.weight, end = input.weight
        beats.push({
          id: `input~:${id}:${ref}`, kind: 'input-weight', node: id, ref, from: start, to: end, budgetMs: 1500,
          commit: (shown, progress = 1) => mapOp(shown, id, (entry) => ({ ...entry, inputs: entry.inputs.map((item) => item.ref === ref ? { ...item, weight: progress >= 1 ? end : round3(start + (end - start) * progress) } : item) })),
        })
      }
      const delta = weightsDelta(current?.weights ?? null, input.weights)
      if (delta.blocks.length || delta.rules || delta.fallback) {
        const start = current?.weights ?? null, end = input.weights
        beats.push({
          id: `input~map:${id}:${ref}`, kind: 'weights-painted', node: id, input: ref, blocks: delta.blocks, rules: delta.rules, budgetMs: 1500,
          commit: (shown, progress = 1) => mapOp(shown, id, (entry) => ({ ...entry, inputs: entry.inputs.map((item) => item.ref === ref ? { ...item, weights: blend(start, end, progress) } : item) })),
        })
      }
    })
    const delta = weightsDelta(now.weights, node.weights)
    if (delta.blocks.length || delta.rules || delta.fallback) {
      const start = now.weights, end = node.weights
      beats.push({
        id: `op~weights:${id}`, kind: 'weights-painted', node: id, input: null, blocks: delta.blocks, rules: delta.rules, budgetMs: 1500,
        commit: (shown, progress = 1) => mapOp(shown, id, (entry) => ({ ...entry, weights: blend(start, end, progress) ?? end })),
      })
    }
  }
  // removals last, so the wires into a removed operation go first
  for (const node of a) {
    if (after.has(node.id)) continue
    const id = node.id
    beats.push({ id: `op-:${id}`, kind: 'op-removed', node: id, label: node.label, budgetMs: 600, commit: (shown) => ({ ...shown, operations: shown.operations.filter((entry) => entry.id !== id) }) })
  }
  void ops
  return beats
}

// ---- the lists ---------------------------------------------------------------------------

function diffSources(a: MergeSource[], b: MergeSource[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  for (const item of a) {
    if (after.has(item.id)) continue
    const id = item.id
    beats.push({ id: `source-:${id}`, kind: 'source-removed', source: id, name: item.name, budgetMs: 600, commit: (shown) => ({ ...shown, sources: shown.sources.filter((entry) => entry.id !== id) }) })
  }
  b.forEach((item, index) => {
    const id = item.id, old = before.get(id)
    if (!old) {
      beats.push({
        id: `source+:${id}`, kind: 'source-added', source: id, name: item.name, budgetMs: 800,
        commit: (shown) => shown.sources.some((entry) => entry.id === id) ? shown : { ...shown, sources: [...shown.sources.slice(0, index), item, ...shown.sources.slice(index)] },
      })
    } else if (old !== item && !same(old, item)) {
      beats.push({ id: `source~:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, sources: mapId(shown.sources, id, () => item) }) })
    }
  })
  return beats
}

/** Fields of a candidate that carry no beat of their own. */
const CANDIDATE_OTHER = ['name', 'note', 'recipe', 'saved', 'sweep', 'parent', 'origin', 'report', 'error', 'createdAt', 'score'] as const
/** A new candidate as its card first shows: waiting in the queue. */
const queuedCandidate = (candidate: MergeCandidate): MergeCandidate => ({ ...candidate, status: candidate.status === 'merging' ? 'merging' : 'queued', progress: null, error: null, report: null, saved: null, score: null })

function diffCandidates(a: MergeCandidate[], b: MergeCandidate[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  const fresh = b.filter((item) => !before.has(item.id))
  if (fresh.length) {
    beats.push({
      id: `candidate+:${fresh.map((item) => item.id).join(',')}`, kind: 'candidate-queued', ids: fresh.map((item) => item.id), budgetMs: 0,
      commit: (shown) => {
        const known = new Set(shown.candidates.map((item) => item.id))
        const add = fresh.filter((item) => !known.has(item.id)).map(queuedCandidate)
        return add.length ? { ...shown, candidates: [...shown.candidates, ...add] } : shown
      },
    })
  }
  for (const item of a) {
    if (after.has(item.id)) continue
    const id = item.id
    beats.push({ id: `candidate-:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, candidates: shown.candidates.filter((entry) => entry.id !== id) }) })
  }
  for (const candidate of b) {
    const id = candidate.id
    let now = before.get(id) ?? queuedCandidate(candidate)
    if (now.status !== 'ready' && candidate.status === 'ready') {
      beats.push({
        id: `candidate=:${id}`, kind: 'candidate-ready', candidate: id, name: candidate.name, budgetMs: 800,
        commit: (shown) => ({ ...shown, candidates: mapId(shown.candidates, id, (current) => ({ ...current, status: 'ready', progress: null, error: null, report: candidate.report })) }),
      })
      now = { ...now, status: 'ready', progress: null, error: null, report: candidate.report }
    } else if (now.status !== candidate.status && (candidate.status === 'failed' || candidate.status === 'cancelled')) {
      beats.push({
        id: `candidate!:${id}`, kind: 'candidate-failed', candidate: id, budgetMs: 800,
        commit: (shown) => ({ ...shown, candidates: mapId(shown.candidates, id, (current) => ({ ...current, status: candidate.status, progress: null, error: candidate.error })) }),
      })
      now = { ...now, status: candidate.status, progress: null, error: candidate.error }
    }
    const running = candidate.status === 'queued' || candidate.status === 'merging'
    if (CANDIDATE_OTHER.some((key) => !same(field(now, key), field(candidate, key))) || (running && now.status !== candidate.status)) {
      beats.push({
        id: `candidate~:${id}`, kind: 'sync', budgetMs: 0,
        commit: (shown) => ({
          ...shown,
          candidates: mapId(shown.candidates, id, (current) => {
            const next = copy(current, candidate, CANDIDATE_OTHER)
            return running ? { ...next, status: candidate.status, progress: candidate.progress } : next
          }),
        }),
      })
    }
  }
  return beats
}

/** Fields of a render that carry no beat of their own. */
const RENDER_OTHER = ['prompt', 'column', 'seed', 'note', 'parameters', 'masks', 'error', 'createdAt', 'finishedAt'] as const
const queuedRender = (render: MergeRender): MergeRender => ({ ...render, status: render.status === 'running' ? 'running' : 'queued', progress: null, error: null, score: null, trace: null })

function diffRenders(a: MergeRender[], b: MergeRender[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  const fresh = b.filter((item) => !before.has(item.id))
  if (fresh.length) {
    beats.push({
      id: `render+:${fresh.map((item) => item.id).join(',')}`, kind: 'render-queued', ids: fresh.map((item) => item.id), budgetMs: 0,
      commit: (shown) => {
        const known = new Set(shown.renders.map((item) => item.id))
        const add = fresh.filter((item) => !known.has(item.id)).map(queuedRender)
        return add.length ? { ...shown, renders: [...shown.renders, ...add] } : shown
      },
    })
  }
  for (const item of a) {
    if (after.has(item.id)) continue
    const id = item.id
    beats.push({ id: `render-:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, renders: shown.renders.filter((entry) => entry.id !== id) }) })
  }
  for (const render of b) {
    const id = render.id
    let now = before.get(id) ?? queuedRender(render)
    if (now.status !== 'complete' && render.status === 'complete') {
      beats.push({ id: `render=:${id}`, kind: 'render-finished', render: id, budgetMs: 800, commit: (shown) => ({ ...shown, renders: mapId(shown.renders, id, (current) => ({ ...current, status: 'complete', progress: null, error: null, finishedAt: render.finishedAt })) }) })
      now = { ...now, status: 'complete', progress: null, error: null, finishedAt: render.finishedAt }
    } else if (now.status !== render.status && (render.status === 'failed' || render.status === 'cancelled')) {
      beats.push({ id: `render!:${id}`, kind: 'render-failed', render: id, budgetMs: 800, commit: (shown) => ({ ...shown, renders: mapId(shown.renders, id, (current) => ({ ...current, status: render.status, progress: null, error: render.error })) }) })
      now = { ...now, status: render.status, progress: null, error: render.error }
    }
    if (now.score === null && render.score !== null) {
      const score = render.score
      beats.push({ id: `render*:${id}`, kind: 'render-scored', render: id, score, budgetMs: 3500, commit: (shown) => ({ ...shown, renders: mapId(shown.renders, id, (current) => ({ ...current, score })) }) })
      now = { ...now, score }
    } else if (now.score !== render.score) {
      const score = render.score
      beats.push({ id: `render~score:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, renders: mapId(shown.renders, id, (current) => ({ ...current, score })) }) })
      now = { ...now, score }
    }
    if (now.trace?.status !== 'complete' && render.trace?.status === 'complete') {
      const trace = render.trace
      beats.push({ id: `trace=:${id}`, kind: 'trace-complete', render: id, budgetMs: 1200, commit: (shown) => ({ ...shown, renders: mapId(shown.renders, id, (current) => ({ ...current, trace })) }) })
      now = { ...now, trace }
    }
    const running = render.status === 'queued' || render.status === 'running'
    if (RENDER_OTHER.some((key) => !same(field(now, key), field(render, key))) || !same(now.trace ?? null, render.trace ?? null) || (running && now.status !== render.status)) {
      beats.push({
        id: `render~:${id}`, kind: 'sync', budgetMs: 0,
        commit: (shown) => ({
          ...shown,
          renders: mapId(shown.renders, id, (current) => {
            const next = { ...copy(current, render, RENDER_OTHER), trace: render.trace ?? null }
            return running ? { ...next, status: render.status, progress: render.progress } : next
          }),
        }),
      })
    }
  }
  return beats
}

const ANALYSIS_OTHER = ['name', 'spec', 'createdAt', 'finishedAt', 'error', 'key'] as const
const queuedAnalysis = (analysis: MergeAnalysis): MergeAnalysis => ({ ...analysis, status: analysis.status === 'running' ? 'running' : 'queued', progress: null, error: null, finishedAt: null, key: null })

function diffAnalyses(a: MergeAnalysis[], b: MergeAnalysis[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  for (const item of a) {
    if (after.has(item.id)) continue
    const id = item.id
    beats.push({ id: `analysis-:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, analyses: shown.analyses.filter((entry) => entry.id !== id) }) })
  }
  for (const analysis of b) {
    const id = analysis.id
    let now = before.get(id)
    if (!now) {
      beats.push({ id: `analysis+:${id}`, kind: 'analysis-queued', analysis: id, name: analysis.name, budgetMs: 0, commit: (shown) => shown.analyses.some((entry) => entry.id === id) ? shown : { ...shown, analyses: [...shown.analyses, queuedAnalysis(analysis)] } })
      now = queuedAnalysis(analysis)
    }
    if (now.status !== 'complete' && analysis.status === 'complete') {
      beats.push({ id: `analysis=:${id}`, kind: 'analysis-complete', analysis: id, budgetMs: 1200, commit: (shown) => ({ ...shown, analyses: mapId(shown.analyses, id, (current) => ({ ...current, status: 'complete', progress: null, error: null, finishedAt: analysis.finishedAt, key: analysis.key })) }) })
      now = { ...now, status: 'complete', progress: null, error: null, finishedAt: analysis.finishedAt, key: analysis.key }
    } else if (now.status !== analysis.status && (analysis.status === 'failed' || analysis.status === 'cancelled')) {
      beats.push({ id: `analysis!:${id}`, kind: 'analysis-failed', analysis: id, budgetMs: 800, commit: (shown) => ({ ...shown, analyses: mapId(shown.analyses, id, (current) => ({ ...current, status: analysis.status, progress: null, error: analysis.error })) }) })
      now = { ...now, status: analysis.status, progress: null, error: analysis.error }
    }
    const running = analysis.status === 'queued' || analysis.status === 'running'
    if (ANALYSIS_OTHER.some((key) => !same(field(now, key), field(analysis, key))) || (running && now.status !== analysis.status)) {
      beats.push({
        id: `analysis~:${id}`, kind: 'sync', budgetMs: 0,
        commit: (shown) => ({
          ...shown,
          analyses: mapId(shown.analyses, id, (current) => {
            const next = copy(current, analysis, ANALYSIS_OTHER)
            return running ? { ...next, status: analysis.status, progress: analysis.progress } : next
          }),
        }),
      })
    }
  }
  return beats
}

const PLOT_OTHER = ['name', 'createdAt', 'base', 'x', 'y', 'prompts', 'error'] as const

function diffPlots(a: MergePlot[], b: MergePlot[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  for (const item of a) {
    if (after.has(item.id)) continue
    const id = item.id
    beats.push({ id: `plot-:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, plots: shown.plots.filter((entry) => entry.id !== id) }) })
  }
  for (const plot of b) {
    const id = plot.id
    let now = before.get(id)
    if (!now) {
      const started: MergePlot = { ...plot, status: 'running', cells: [], error: null }
      beats.push({ id: `plot+:${id}`, kind: 'plot-started', plot: id, name: plot.name, budgetMs: 0, commit: (shown) => shown.plots.some((entry) => entry.id === id) ? shown : { ...shown, plots: [...shown.plots, started] } })
      now = started
    }
    for (const cell of plot.cells) {
      if (now.cells.some((item) => item.x === cell.x && item.y === cell.y)) continue
      beats.push({
        id: `plot-cell:${id}:${cell.x}:${cell.y}`, kind: 'plot-cell-ready', plot: id, x: cell.x, y: cell.y, budgetMs: 700,
        commit: (shown) => ({ ...shown, plots: mapId(shown.plots, id, (current) => current.cells.some((item) => item.x === cell.x && item.y === cell.y) ? current : { ...current, cells: [...current.cells, cell] }) }),
      })
    }
    now = { ...now, cells: plot.cells }
    if (now.status !== plot.status && plot.status === 'complete') {
      beats.push({ id: `plot=:${id}`, kind: 'plot-done', plot: id, budgetMs: 1200, commit: (shown) => ({ ...shown, plots: mapId(shown.plots, id, (current) => ({ ...current, status: 'complete', cells: plot.cells })) }) })
      now = { ...now, status: 'complete' }
    } else if (now.status !== plot.status && (plot.status === 'failed' || plot.status === 'cancelled')) {
      beats.push({ id: `plot!:${id}`, kind: 'plot-failed', plot: id, budgetMs: 800, commit: (shown) => ({ ...shown, plots: mapId(shown.plots, id, (current) => ({ ...current, status: plot.status, error: plot.error })) }) })
      now = { ...now, status: plot.status }
    }
    if (PLOT_OTHER.some((key) => !same(field(now, key), field(plot, key))) || now.status !== plot.status || !same(now.cells, plot.cells)) {
      beats.push({ id: `plot~:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, plots: mapId(shown.plots, id, (current) => ({ ...copy(current, plot, PLOT_OTHER), status: plot.status, cells: plot.cells })) }) })
    }
  }
  return beats
}

const OPTIMIZE_OTHER = ['name', 'createdAt', 'goal', 'prompts', 'dimensions', 'budget', 'population', 'seed', 'base', 'status', 'error'] as const

function diffOptimizations(a: MergeOptimization[], b: MergeOptimization[]): MergeBeat[] {
  if (a === b) return []
  const beats: MergeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  for (const item of a) {
    if (after.has(item.id)) continue
    const id = item.id
    beats.push({ id: `optimize-:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, optimizations: shown.optimizations.filter((entry) => entry.id !== id) }) })
  }
  for (const run of b) {
    const id = run.id
    let now = before.get(id)
    if (!now) {
      const started: MergeOptimization = { ...run, status: 'running', trials: [], best: null, error: null }
      beats.push({ id: `optimize+:${id}`, kind: 'optimize-started', run: id, name: run.name, budgetMs: 0, commit: (shown) => shown.optimizations.some((entry) => entry.id === id) ? shown : { ...shown, optimizations: [...shown.optimizations, started] } })
      now = started
    }
    const seen = new Map(now.trials.map((trial) => [trial.candidate, trial]))
    for (const trial of run.trials) {
      const old = seen.get(trial.candidate), candidate = trial.candidate
      const put = (shown: MergeStaged, next: MergeOptimization['trials'][number]): MergeStaged => ({
        ...shown,
        optimizations: mapId(shown.optimizations, id, (current) => ({ ...current, trials: current.trials.some((item) => item.candidate === candidate) ? current.trials.map((item) => item.candidate === candidate ? next : item) : [...current.trials, next] })),
      })
      if (trial.score !== null && old?.score == null) {
        const score = trial.score
        beats.push({ id: `trial*:${id}:${candidate}`, kind: 'trial-scored', run: id, candidate, score, budgetMs: 3500, commit: (shown) => put(shown, trial) })
      } else if (!old || !same(old, trial)) {
        beats.push({ id: `trial~:${id}:${candidate}`, kind: 'sync', budgetMs: 0, commit: (shown) => put(shown, trial) })
      }
    }
    if ((now.best ?? null) !== (run.best ?? null)) {
      const best = run.best
      beats.push(best
        ? { id: `best:${id}:${best}`, kind: 'best-changed', run: id, candidate: best, budgetMs: 1200, commit: (shown) => ({ ...shown, optimizations: mapId(shown.optimizations, id, (current) => ({ ...current, best })) }) }
        : { id: `best:${id}:none`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, optimizations: mapId(shown.optimizations, id, (current) => ({ ...current, best: null })) }) })
    }
    if (OPTIMIZE_OTHER.some((key) => !same(field(now, key), field(run, key)))) {
      beats.push({ id: `optimize~:${id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, optimizations: mapId(shown.optimizations, id, (current) => copy(current, run, OPTIMIZE_OTHER)) }) })
    }
  }
  return beats
}

/** What changed from `a` (what the view shows, plus the beats still to land) to `b` (the live state), as beats in the order Bit performs them. */
export function diffMerge(a: MergeStaged, b: MergeStaged): MergeBeat[] {
  const beats: MergeBeat[] = []
  if (a.tab !== b.tab) {
    const tab = b.tab
    beats.push({ id: `tab:${tab}`, kind: 'tab-switched', tab, budgetMs: 0, commit: (shown) => ({ ...shown, tab }) })
  }
  beats.push(...diffSources(a.sources, b.sources))
  beats.push(...diffOps(a.operations, b.operations))
  if (a.output !== b.output && (a.output.node !== b.output.node || !same(a.output.settings, b.output.settings))) {
    const output = b.output
    beats.push(a.output.node !== output.node
      ? { id: `output:${output.node ?? 'none'}`, kind: 'output-changed', node: output.node, budgetMs: 800, commit: (shown) => ({ ...shown, output }) }
      : { id: 'output:settings', kind: 'output-changed', node: output.node, budgetMs: 800, commit: (shown) => ({ ...shown, output }) })
  }
  beats.push(...diffCandidates(a.candidates, b.candidates))
  beats.push(...diffRenders(a.renders, b.renders))
  beats.push(...diffAnalyses(a.analyses, b.analyses))
  beats.push(...diffPlots(a.plots, b.plots))
  beats.push(...diffOptimizations(a.optimizations, b.optimizations))
  return beats
}
