import { type Act, type BitAdapter, type Choreography, type Cue, type GearId, num, type PresenceStep, type Probe, type Rec, scoreText, short, text } from '~/components/bit'
import { diffMerge, type MergeBeat, type MergeStaged } from './diff'

type MergeCue = Cue<MergeStaged, MergeBeat>
type Scored = Extract<MergeBeat, { kind: 'render-scored' | 'trial-scored' }>

/** Calls that take a while: Bit works in his dock while they run and nothing else is going on. */
const LONG = new Set(['merge', 'sweep', 'render', 'trace', 'segment', 'activations', 'analyze', 'plot', 'optimize', 'scout_models', 'scout_report'])

const render = (id: string) => `render:${id}`
const trial = (id: string) => `trial:${id}`
const tab = (name: string) => `tab:${name}`
/** Where a wire starts: a source (a letter) or an operation. */
const endOf = (ref: string, cue: MergeCue): string => cue.stage.project().operations.some((node) => node.id === ref) || cue.stage.target.operations.some((node) => node.id === ref) ? `op:${ref}` : `source:${ref}`

/** Bit flies over to the render a call names and studies it, glasses on: the thinking beat alone. */
const glance = (input: Rec): PresenceStep | null => {
  const id = text(input.render)
  return id ? { action: 'judge', target: render(id), fallback: 'test-board', stage: 'inspect', score: null } : null
}

/**
 * What each Merge tool call carries and says when it starts, and where it looks. Targets are `data-merge` ids on the page's
 * elements:
 *   tab:<tab>  source:<letter>  add-source  canvas  op:<id>  edge:<from>><to>:<slot>  output  inspector  method  param:<name>
 *   input:<ref>  matrix  matrix:<block>  matrix:<block>:<element>  band:<band>  rules  tensors  merge-button  candidate:<id>  ram
 *   test-board  render:<id>  prompt:<id>  plot:<id>  plot-cell:<plot>:<x>:<y>  optimize:<run>  trial:<candidate>  analysis:<id>
 *   trace:<render>  region  save  lineage
 * What a step shows is decided by the experiment's state changes (diff.ts), never by a tool call's result. A tool this table does
 * not know is only carried out: the changes it makes still appear as beats.
 */
const ACT: Record<string, Act<MergeStaged, MergeBeat>> = {
  models: { gear: 'binoculars', line: (input) => text(input.query) ? `Looking for ${short(text(input.query)!, 24)}` : 'Scanning the models', step: () => ({ action: 'scan', target: 'add-source', fallback: 'canvas' }) },
  read_model: { gear: 'magnifier', line: () => 'Reading the model', step: (input) => ({ action: 'look', target: `source:${text(input.model) ?? ''}`, fallback: 'add-source' }) },
  tensors: { gear: 'magnifier', line: () => 'Reading the tensors', step: () => ({ action: 'scan', target: 'tensors', fallback: 'inspector' }) },
  scout_models: { gear: 'binoculars', line: () => 'Peering out at Civitai', step: () => ({ action: 'look', target: 'add-source', fallback: 'canvas' }) },
  scout_report: { gear: 'binoculars', line: () => 'Peering out at Civitai', step: () => ({ action: 'look', target: 'add-source', fallback: 'canvas' }) },
  status: { gear: 'clipboard', line: () => 'Checking the plan' },
  // Calls whose changes arrive as beats: only what Bit carries and says if nothing shows up.
  add_source: { gear: 'wrench', line: () => 'Adding a model' },
  remove_source: { gear: 'wrench', line: () => 'Taking a model out' },
  replace_source: { gear: 'wrench', line: (input) => text(input.source) ? `Swapping the model behind ${short(text(input.source)!, 4)}` : 'Swapping a model' },
  set_inputs: { gear: 'wrench', line: () => 'Wiring the inputs' },
  set_method: { gear: 'wrench', line: (input) => text(input.method) ? `Switching to ${short(text(input.method)!, 22)}` : 'Switching the method' },
  set_component: { gear: 'wrench', line: () => 'Switching a component' },
  bake_lora: { gear: 'wrench', line: () => 'Baking in a LoRA' },
  set_weights: { gear: 'brush', line: () => 'Painting the weights' },
  set_output: { gear: 'wrench', line: () => 'Setting the output' },
  add_operation: { gear: 'wrench', line: (input) => text(input.method) ? `Adding ${short(text(input.method)!, 22)}` : 'Adding an operation' },
  connect: { gear: 'wrench', line: () => 'Wiring it up' },
  remove_operation: { gear: 'wrench', line: () => 'Taking an operation out' },
  set_operation: { gear: 'wrench', line: () => 'Tuning an operation' },
  merge: { gear: 'hammer', line: () => 'Merging' },
  sweep: { gear: 'flask', line: () => 'Setting up the sweep' },
  drop: { gear: 'scissors', line: () => 'Freeing the RAM', step: () => ({ action: 'press', target: 'ram', fallback: 'merge-button' }) },
  set_prompts: { gear: 'clipboard', line: () => 'Writing the test prompts', step: () => ({ action: 'pin', target: 'test-board', fallback: tab('test') }) },
  render: { gear: 'camera', line: (input) => `Rendering ${num(input.count) ?? 'the test'}` },
  // Nothing changes on screen for a look (or a rating of an old render), so Bit looks at the render itself; a rating's score then
  // arrives as a verdict.
  look: { gear: 'glasses', state: 'inspect', line: () => 'Let me look…', step: (input) => glance(input) ?? { action: 'look', target: 'test-board', fallback: tab('test') }, studies: () => null },
  compare: { gear: 'glasses', state: 'inspect', line: () => 'Comparing them side by side', step: () => ({ action: 'look', target: 'test-board', fallback: tab('test') }), studies: () => null },
  rate: { gear: 'glasses', state: 'inspect', line: (input) => text(input.render) ? 'Judging it' : null, step: glance, studies: (input) => text(input.render) ? render(text(input.render)!) : null },
  // Tracing and the regions of a picture.
  trace: { gear: 'goggles', line: () => 'Tracing the math', step: (input) => ({ action: 'scan', target: render(text(input.render) ?? ''), fallback: 'test-board' }) },
  segment: { gear: 'magnifier', line: (input) => text(input.phrase) ? `Outlining ${short(text(input.phrase)!, 22)}` : 'Outlining the region', step: (input) => ({ action: 'scan', target: render(text(input.render) ?? ''), fallback: 'test-board' }) },
  activations: { gear: 'goggles', line: () => 'Reading the activations', step: (input) => ({ action: 'look', target: `trace:${text(input.render) ?? ''}`, fallback: render(text(input.render) ?? '') }) },
  take_weights: { gear: 'brush', line: () => 'Taking the weights across', step: () => ({ action: 'pin', target: 'matrix', fallback: 'canvas' }) },
  // Reading the numbers: the analysis, the XY plot, the optimizer.
  analyze: { gear: 'magnifier', line: (input) => text(input.kind) ? `Running a ${short(text(input.kind)!, 18)} analysis` : 'Analyzing the models' },
  plot: { gear: 'flask', line: () => 'Setting up the plot' },
  optimize: { gear: 'dice', line: () => 'Searching the weights' },
  presets: { gear: 'clipboard', line: () => 'Checking the presets', step: () => ({ action: 'look', target: 'matrix', fallback: 'canvas' }) },
  fork: { gear: 'scissors', line: () => 'Forking a candidate', step: (input) => ({ action: 'press', target: `candidate:${text(input.candidate) ?? ''}`, fallback: 'lineage' }) },
  import_recipe: { gear: 'clipboard', line: () => 'Reading the recipe', step: () => ({ action: 'pin', target: 'canvas', fallback: tab('build') }) },
  export_candidate: { gear: 'backpack', line: () => 'Packing the export', step: () => ({ action: 'pin', target: 'save', fallback: tab('candidates') }) },
  fill_save_form: { gear: 'clipboard', line: () => 'Your turn: the form is filled in', step: () => ({ action: 'press', target: 'save', fallback: tab('candidates') }) },
}

const scoredTarget = (beat: Scored) => beat.kind === 'render-scored' ? render(beat.render) : trial(beat.candidate)

/** Scores that come together are judged in one trip, the glasses staying on; a render Bit already studied gets its verdict alone. */
function judging(group: Scored[], cue: MergeCue): Choreography {
  const steps = group.map((beat, index): PresenceStep => {
    const target = scoredTarget(beat)
    const verdict = index === 0 && cue.inspected(target)
    return { action: 'judge', target, fallback: beat.kind === 'render-scored' ? 'test-board' : `optimize:${beat.run}`, gear: 'glasses', score: beat.score, stage: verdict ? 'verdict' : 'full', brief: index > 0, ...cue.lands(beat) }
  })
  return { id: group[0].id, gear: 'glasses', state: 'inspect', line: steps[0].stage === 'verdict' ? null : cue.tool?.name === 'rate' ? 'Judging it' : 'Let me look…', steps }
}

/** How each change of the experiment is acted out, landing at its moment. */
function performance(beat: MergeBeat, cue: MergeCue): Choreography {
  const hook = cue.lands(beat)
  const make = (gear: GearId | null | undefined, line: string | null, steps: PresenceStep[]): Choreography => ({ id: beat.id, gear, state: 'idle', line, steps: steps.map((step) => ({ ...step, ...hook })) })
  switch (beat.kind) {
    case 'tab-switched': return make(undefined, null, [{ action: 'press', target: tab(beat.tab) }])
    case 'source-added': return make('wrench', `Adding ${short(beat.name)}`, [{ action: 'press', target: 'add-source', fallback: 'canvas', label: short(beat.name) }])
    case 'source-removed': return make('wrench', `Taking out ${short(beat.name)}`, [{ action: 'toss', target: `source:${beat.source}`, fallback: 'add-source', label: short(beat.name) }])
    case 'op-added': return make('wrench', `Adding ${short(beat.label, 22)}`, [{ action: 'pin', target: 'canvas', fallback: tab('build'), label: short(beat.label, 22) }])
    case 'op-removed': return make('wrench', `Taking out ${short(beat.label, 22)}`, [{ action: 'toss', target: `op:${beat.node}`, fallback: 'canvas', label: short(beat.label, 22) }])
    case 'op-changed': return beat.param === null
      ? make('wrench', `${short(beat.label, 20)} to ${short(beat.method, 20)}`, [{ action: 'press', target: 'method', fallback: `op:${beat.node}` }])
      : make('wrench', `Tuning ${short(beat.param, 20)}`, [{ action: 'twist', target: `param:${beat.param}`, fallback: `op:${beat.node}` }])
    case 'edge-connected': return make('wrench', `Wiring ${beat.from} into ${short(beat.to, 16)}`, [{ action: 'drag', from: endOf(beat.from, cue), target: `op:${beat.to}`, fallback: 'canvas', label: short(beat.label, 16) }])
    case 'edge-removed': return make('wrench', `Unplugging ${beat.from}`, [{ action: 'toss', target: `edge:${beat.from}>${beat.to}:${beat.slot}`, fallback: `op:${beat.to}`, label: beat.from }])
    case 'input-weight': return make('wrench', `${beat.ref} to ${beat.to}`, [{ action: 'twist', target: `input:${beat.ref}`, fallback: `op:${beat.node}` }])
    case 'weights-painted': {
      const target = beat.input ? `input:${beat.input}` : beat.blocks.length ? `matrix:${beat.blocks[0]}` : beat.rules ? 'rules' : 'matrix'
      const many = beat.blocks.length > 1 ? ` (${beat.blocks.length} blocks)` : ''
      return make('brush', beat.rules && !beat.blocks.length ? 'Writing a rule' : `Painting the weights${many}`, [{ action: 'pin', target, fallback: beat.input ? `op:${beat.node}` : 'matrix' }])
    }
    case 'output-changed': return make('wrench', 'Setting the output', [{ action: 'press', target: 'output', fallback: 'canvas' }])
    case 'candidate-queued': return make('hammer', `Merging ${beat.ids.length > 1 ? beat.ids.length : 'a candidate'}`, [{ action: 'press', target: 'merge-button', fallback: tab('candidates') }])
    case 'candidate-ready': return make('hammer', null, [{ action: 'flash', target: `candidate:${beat.candidate}`, fallback: 'merge-button' }])
    case 'candidate-failed': return make('bent-wrench', "That merge didn't work", [{ action: 'shrug', target: `candidate:${beat.candidate}`, fallback: 'merge-button' }])
    case 'render-queued': return make('camera', `Rendering ${beat.ids.length}`, [{ action: 'press', target: 'test-board', fallback: tab('test') }])
    case 'render-finished': return make('camera', null, [{ action: 'flash', target: render(beat.render), fallback: 'test-board' }])
    case 'render-failed': return make('bent-wrench', "That one didn't work", [{ action: 'shrug', target: render(beat.render), fallback: 'test-board' }])
    case 'trace-complete': return make('goggles', 'Traced', [{ action: 'flash', target: `trace:${beat.render}`, fallback: render(beat.render) }])
    case 'analysis-queued': return make('magnifier', `Analyzing ${short(beat.name, 22)}`, [{ action: 'press', target: `analysis:${beat.analysis}`, fallback: tab('analyze') }])
    case 'analysis-complete': return make('magnifier', null, [{ action: 'flash', target: `analysis:${beat.analysis}`, fallback: tab('analyze') }])
    case 'analysis-failed': return make('bent-wrench', "That analysis didn't work", [{ action: 'shrug', target: `analysis:${beat.analysis}`, fallback: tab('analyze') }])
    case 'plot-started': return make('flask', `Plotting ${short(beat.name, 22)}`, [{ action: 'press', target: `plot:${beat.plot}`, fallback: tab('plot') }])
    case 'plot-cell-ready': return make('flask', null, [{ action: 'flash', target: `plot-cell:${beat.plot}:${beat.x}:${beat.y}`, fallback: `plot:${beat.plot}` }])
    case 'plot-done': return make(null, null, [{ action: 'cheer', target: `plot:${beat.plot}`, fallback: tab('plot'), label: 'Plot done!' }])
    case 'plot-failed': return make('bent-wrench', "The plot didn't finish", [{ action: 'shrug', target: `plot:${beat.plot}`, fallback: tab('plot') }])
    case 'optimize-started': return make('dice', `Searching: ${short(beat.name, 20)}`, [{ action: 'press', target: `optimize:${beat.run}`, fallback: tab('optimize') }])
    case 'best-changed': {
      const run = cue.stage.project().optimizations.find((item) => item.id === beat.run)
      const score = run?.trials.find((item) => item.candidate === beat.candidate)?.score ?? null
      return make(null, null, [{ action: 'cheer', target: trial(beat.candidate), fallback: `optimize:${beat.run}`, label: score !== null ? `New best: ${scoreText(score)}!` : 'New best!' }])
    }
    default: return make(undefined, null, [])
  }
}

/** The render a rating is most likely about: the oldest of the lately queued ones that has a picture and no score yet. */
function awaitingVerdict(cue: MergeCue): string | null {
  const renders = new Map(cue.stage.target.renders.map((item) => [render(item.id), item]))
  const waiting = cue.recent.find((target) => { const item = renders.get(target); return !cue.studied.has(target) && item && item.status !== 'failed' && item.status !== 'cancelled' && item.score === null })
  return waiting ?? cue.recent.at(-1) ?? null
}

// ---- the lock ----------------------------------------------------------------------------

/** What a held interaction on the page was about, which picks Bit's question. */
type Topic = 'recipe' | 'sources' | 'test' | 'candidate' | 'save' | 'job' | 'delete' | 'fallback'

const QUESTIONS: Record<string, { search: string; ask: string }> = {
  recipe: { search: "Careful — I'm trying recipes on this graph right now. Changing it would spoil the comparison. Want me to stop and hand it over?", ask: "I'm working on this recipe right now. Want me to stop so you can take over?" },
  sources: { search: "I'm testing these models against each other right now. Want me to stop so you can take over?", ask: "I'm using these models right now. Want me to stop so you can take over?" },
  test: { search: 'Every candidate renders these exact prompts, so changing them mid-run would make the scores meaningless. Should I stop so you can edit them?', ask: "I'm rendering these tests right now. Should I stop so you can change them?" },
  candidate: { search: "These candidates are part of my search — changing one now would lose part of it. Stop me first?", ask: "I'm working with these candidates right now. Want me to stop so you can take over?" },
  save: { search: 'I fill the Save form for you, but only you save. Want me to stop first?', ask: 'I filled in the Save form for you to check. Want me to stop so you can take over?' },
  job: { search: "I'm in the middle of a run that uses the same engine. Want me to stop and give it back to you?", ask: "I'm in the middle of something that uses the same engine. Want me to stop and give it back to you?" },
  delete: { search: "That is one of my results — deleting it now would lose part of the search. Stop me first?", ask: "I'm still working with these — deleting one now could break what I'm doing. Stop me first?" },
  fallback: { search: "I'm working here right now. Do you want me to stop and give it back to you?", ask: "I'm working here right now. Do you want me to stop and give it back to you?" },
}

const JOB_WORDS = /\b(merge|sweep|plot|optimi[sz]e|analy[sz]e|trace|compare|decompose|render)\b/i

/** What a click on `element` (or a keypress `key`) concerns, from its closest `data-merge` id, its role and its words. */
function topicOf(element: Probe | null, key?: string): Topic {
  if (key !== undefined) {
    if (/^[rR]$/.test(key)) return 'test'
    if (/^[tTcCsS]$/.test(key)) return 'job'
    if (/^[aAoO]$/.test(key)) return 'recipe'
    return 'fallback'
  }
  if (!element) return 'fallback'
  if (element.closest('button[aria-label^="Delete"]')) return 'delete'
  const id = element.closest('[data-merge]')?.getAttribute('data-merge') ?? ''
  if (id === 'save') return 'save'
  if (id === 'source' || id === 'add-source' || id.startsWith('source:')) return 'sources'
  if (/^(canvas|output|inspector|method|rules|tensors|matrix|ram)$/.test(id) || /^(op|edge|param|input|matrix|band):/.test(id)) return 'recipe'
  if (id === 'test-board' || /^(render|prompt):/.test(id)) return 'test'
  if (id === 'lineage' || id.startsWith('candidate:')) return 'candidate'
  if (id === 'merge-button' || id === 'region' || /^(plot|plot-cell|optimize|trial|analysis|trace):/.test(id)) return 'job'
  const button = element.closest('button')
  const words = `${button?.getAttribute('aria-label') ?? ''} ${button?.textContent ?? ''}`
  if (button && JOB_WORDS.test(words)) return 'job'
  return 'fallback'
}

function questionFor(topic: string, searching: boolean): string {
  const entry = QUESTIONS[topic] ?? QUESTIONS.fallback
  return searching ? entry.search : entry.ask
}

/** Bit in a Merge experiment, in his hard hat: he acts out the experiment's own changes (diff.ts) and, while the merge agent works,
 * guards the page. */
export const MERGE_BIT: BitAdapter<MergeStaged, MergeBeat> = {
  attribute: 'data-merge',
  diff: diffMerge,
  together: (first, next) => (first.kind === 'render-scored' || first.kind === 'trial-scored') && first.kind === next.kind,
  perform: (beats, cue) => {
    const scored = beats.filter((beat): beat is Scored => beat.kind === 'render-scored' || beat.kind === 'trial-scored')
    return scored.length ? judging(scored, cue) : performance(beats[0], cue)
  },
  acts: ACT,
  long: LONG,
  study: {
    // a rating is about the render the call names, else the one waiting for its score
    about: (_entry, cue) => {
      const id = text(cue.tool?.input.render)
      const target = id ? render(id) : awaitingVerdict(cue)
      return target ? { target, fallback: 'test-board' } : null
    },
    // the question can reach the page before the finished picture does
    shown: ({ target }, cue) => !cue.stage.unclaimed().some((beat) => beat.kind === 'render-finished' && render(beat.render) === target)
      && cue.stage.project().renders.find((item) => render(item.id) === target)?.status === 'complete',
    reveals: (beat, target) => beat.kind === 'render-finished' && render(beat.render) === target,
    verdict: (beat, target) => (beat.kind === 'render-scored' && render(beat.render) === target) || (beat.kind === 'trial-scored' && trial(beat.candidate) === target),
    subjects: (beat) => beat.kind === 'render-queued' ? beat.ids.map(render) : [],
  },
  lock: {
    topic: topicOf,
    question: (topic, { task, calls }) => questionFor(topic, task || calls.some((entry) => entry.running && (entry.name === 'optimize' || entry.name === 'plot' || entry.name === 'sweep'))),
    // the matrix is painted by dragging, and sliders of parameters and input weights are dragged, never clicked
    drag: '[data-merge^="matrix"], [data-merge^="band:"], [data-merge^="param:"], [data-merge^="input:"]',
    // switching tabs only changes what is shown
    free: '[data-merge^="tab:"]',
  },
  hat: 'hard-hat',
}
