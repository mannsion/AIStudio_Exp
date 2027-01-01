import { type Act, type BitAdapter, type Choreography, type Cue, type GearId, num, type PresenceStep, type Rec, scoreText, short, text } from '~/components/bit'
import { diffForge, type ForgeBeat, type ForgeStaged } from './diff'
import { questionFor, topicOf } from './lock'

type ForgeCue = Cue<ForgeStaged, ForgeBeat>
type Scored = Extract<ForgeBeat, { kind: 'render-scored' }>

/** Calls that take a while: Bit works in his dock while they run and nothing else is going on. */
const LONG = new Set(['render', 'explore', 'dissect', 'trace', 'hunt', 'forge', 'forge_test', 'ablate', 'attribute', 'scout_models', 'scout_report'])

const render = (id: string) => `render:${id}`
const renderTarget = (input: Rec) => render(text(input.render) ?? '')
/** Bit flies over to the render a call names and studies it, glasses on: the thinking beat alone. */
const glance = (input: Rec): PresenceStep | null => {
  const id = text(input.render)
  return id ? { action: 'judge', target: render(id), fallback: 'stream', stage: 'inspect', score: null } : null
}

/**
 * What each forge tool call carries and says when it starts, and where it looks. Targets are `data-forge` ids on the session
 * view's elements:
 *   shelf:<sha256>             a shelf card            shelf                the shelf itself
 *   rack:<sha256>              a rack strip            rack                 the rack's drop zone
 *   rack:<sha256>:strength     its strength fader      rack:<sha256>:blocks its block painter
 *   render:<id>                a render tile           stream               the render stream
 *   mode:<mode>                a mode tab (explore, dissect, trace, forge, hunt)
 *   run  save  forge  hunt     the Run and Save buttons, the forge and hunt panels
 *   signature:<id>             a signature row         concept  setup       the concept and setup fields
 * What a step shows is decided by the session's state changes (diff.ts), never by a tool call's result.
 */
const ACT: Record<string, Act<ForgeStaged, ForgeBeat>> = {
  shelf: { gear: 'binoculars', line: (input) => text(input.query) ? `Looking for ${short(text(input.query)!, 24)}` : 'Scanning the shelf', step: () => ({ action: 'scan', target: 'shelf' }) },
  scout_models: { gear: 'binoculars', line: () => 'Peering out at Civitai', step: () => ({ action: 'look', target: 'shelf' }) },
  scout_report: { gear: 'binoculars', line: () => 'Peering out at Civitai', step: () => ({ action: 'look', target: 'shelf' }) },
  concept: { gear: 'brush', line: () => 'Writing the concept', step: () => ({ action: 'pin', target: 'concept' }) },
  setup: { gear: 'wrench', line: () => 'Setting up', step: () => ({ action: 'twist', target: 'setup' }) },
  dissect: { gear: 'magnifier', line: () => 'Outlining the features', step: (input) => ({ action: 'scan', target: renderTarget(input), fallback: 'stream' }) },
  trace: { gear: 'goggles', line: () => 'Tracing the math', step: (input) => ({ action: 'scan', target: renderTarget(input), fallback: 'stream' }) },
  attribute: { gear: 'magnifier', line: (input) => text(input.feature) ? `Who made the ${short(text(input.feature)!, 22)}?` : 'Who made that?', step: (input) => ({ action: 'look', target: renderTarget(input), fallback: 'stream' }) },
  ablate: { gear: 'flask', line: () => 'Proving it', step: (input) => text(input.signature) ? { action: 'look', target: `signature:${text(input.signature)}`, fallback: 'stream' } : { action: 'look', target: renderTarget(input), fallback: 'stream' } },
  signature: { gear: 'magnifier', line: (input) => `Ticking ${short(text(input.name) ?? 'components', 22)} into a signature`, step: () => ({ action: 'pin', target: 'forge', fallback: 'stream' }) },
  hunt: { gear: 'rifle', line: (input) => `Hunting ${short(text(input.trait) ?? 'the trait', 20)}`, step: () => ({ action: 'scan', target: 'hunt', fallback: 'stream' }) },
  forge: { gear: 'hammer', line: () => 'Forging' },
  forge_test: { gear: 'hammer', line: () => 'Testing the draft' },
  fill_save_form: { gear: 'clipboard', line: () => 'Your turn: the form is filled in', step: () => ({ action: 'press', target: 'save' }) },
  stop_task: { gear: 'clipboard', line: () => 'Stopping the task', step: () => ({ action: 'press', target: 'run' }) },
  // Nothing changes on screen for a look (or a rating of an old render), so Bit looks at the render itself; a rating's score
  // then arrives as a verdict.
  look: { gear: 'glasses', state: 'inspect', line: (input) => text(input.render) ? 'Let me look…' : null, step: glance, studies: () => null },
  rate: { gear: 'glasses', state: 'inspect', line: (input) => text(input.render) ? 'Judging it' : null, step: glance, studies: (input) => text(input.render) ? render(text(input.render)!) : null },
  // Calls whose changes arrive as beats: only what Bit carries and says if nothing shows up.
  rack_add: { gear: 'wrench', line: () => 'Working on the rack' },
  rack_set: { gear: 'wrench', line: () => 'Working on the rack' },
  rack_remove: { gear: 'wrench', line: () => 'Working on the rack' },
  rack_clear: { gear: 'wrench', line: () => 'Clearing the rack' },
  render: { gear: 'camera', line: (input) => `Rendering ${num(input.count) ?? (Array.isArray(input.seeds) ? input.seeds.length : 1)}` },
  explore: { gear: 'dice', line: () => 'Rolling the dice' },
}

/** Scores that come together are judged in one trip, the glasses staying on; a render Bit already studied gets its verdict alone. */
function judging(group: Scored[], cue: ForgeCue): Choreography {
  const steps = group.map((beat, index): PresenceStep => {
    const verdict = index === 0 && cue.inspected(render(beat.render))
    return { action: 'judge', target: render(beat.render), fallback: 'stream', gear: 'glasses', score: beat.score, stage: verdict ? 'verdict' : 'full', brief: index > 0, ...cue.lands(beat) }
  })
  return { id: group[0].id, gear: 'glasses', state: 'inspect', line: steps[0].stage === 'verdict' ? null : cue.tool?.name === 'rate' ? 'Judging it' : 'Let me look…', steps }
}

/** How each change of the session is acted out, landing at its moment. */
function performance(beat: ForgeBeat, cue: ForgeCue): Choreography {
  const hook = cue.lands(beat)
  const searching = cue.tool?.name === 'explore'
  const make = (gear: GearId | null | undefined, line: string | null, steps: PresenceStep[]): Choreography => ({ id: beat.id, gear, state: 'idle', line, steps: steps.map((step) => ({ ...step, ...hook })) })
  switch (beat.kind) {
    case 'lora-added': {
      const name = short(beat.name)
      return make('wrench', searching ? `Trying ${name} at ${beat.strength}` : cue.tool?.name === 'rack_add' ? `Grabbing ${name}` : `Adding ${name}`,
        [{ action: 'drag', from: `shelf:${beat.sha}`, target: 'rack', label: name }])
    }
    case 'lora-removed': return make('wrench', searching ? `Dropping ${short(beat.name)}` : `Taking off ${short(beat.name)}`, [{ action: 'toss', target: `rack:${beat.sha}`, fallback: 'rack', label: short(beat.name) }])
    case 'strength-changed': return make('wrench', `${short(beat.name, 20)} to ${beat.to}`, [{ action: 'twist', target: `rack:${beat.sha}:strength`, fallback: `rack:${beat.sha}` }])
    case 'lora-muted': return make('wrench', `${beat.muted ? 'Muting' : 'Unmuting'} ${short(beat.name, 20)}`, [{ action: 'press', target: `rack:${beat.sha}`, fallback: 'rack' }])
    case 'lora-blocks': return make('brush', `Painting ${short(beat.name, 20)}'s blocks`, [{ action: 'pin', target: `rack:${beat.sha}:blocks`, fallback: `rack:${beat.sha}` }])
    case 'lora-components': return make('wrench', `Switching ${short(beat.name, 20)}'s components`, [{ action: 'press', target: `rack:${beat.sha}`, fallback: 'rack' }])
    case 'mode-changed': return make(undefined, null, [{ action: 'press', target: `mode:${beat.mode}` }])
    case 'render-queued': return make('camera', `Rendering ${beat.ids.length}`, [{ action: 'press', target: 'run', fallback: 'stream' }])
    case 'render-finished': return make('camera', null, [{ action: 'flash', target: render(beat.render), fallback: 'stream' }])
    case 'render-failed': return make('bent-wrench', "That one didn't work", [{ action: 'shrug', target: render(beat.render), fallback: 'stream' }])
    case 'best-changed': {
      const score = cue.stage.project().renders.find((item) => item.id === beat.render)?.concept ?? null
      return make(null, null, [{ action: 'cheer', target: render(beat.render), fallback: 'stream', label: score !== null ? `New best: ${scoreText(score)}!` : 'New best!' }])
    }
    case 'draft-added': return make('hammer', 'Forged', [{ action: 'mint', target: 'mode:forge', fallback: 'stream', label: 'forged!' }])
    default: return make(undefined, null, [])
  }
}

/** The render a rating is most likely about: the oldest of the lately queued ones that has a picture and no score yet. */
function awaitingVerdict(cue: ForgeCue): string | null {
  const renders = new Map(cue.stage.target.renders.map((item) => [render(item.id), item]))
  const waiting = cue.recent.find((target) => { const item = renders.get(target); return !cue.studied.has(target) && item && item.status !== 'failed' && item.status !== 'cancelled' && item.concept === null })
  return waiting ?? cue.recent.at(-1) ?? null
}

/** Bit in a LoRA Forge session, the miner in his mining helmet: he acts out the session's own changes (diff.ts) and, while the
 * forge agent works, guards the session view. */
export const FORGE_BIT: BitAdapter<ForgeStaged, ForgeBeat> = {
  attribute: 'data-forge',
  diff: diffForge,
  together: (first, next) => first.kind === 'render-scored' && next.kind === 'render-scored',
  perform: (beats, cue) => {
    const scored = beats.filter((beat): beat is Scored => beat.kind === 'render-scored')
    return scored.length ? judging(scored, cue) : performance(beats[0], cue)
  },
  acts: ACT,
  long: LONG,
  study: {
    // a rating while a search runs is about the render the call names, else the one waiting for its score
    about: (_entry, cue) => {
      const id = text(cue.tool?.input.render)
      const target = id ? render(id) : awaitingVerdict(cue)
      return target ? { target, fallback: 'stream' } : null
    },
    // the question can reach the view before the finished picture does
    shown: ({ target }, cue) => !cue.stage.unclaimed().some((beat) => beat.kind === 'render-finished' && render(beat.render) === target)
      && cue.stage.project().renders.find((item) => render(item.id) === target)?.status === 'complete',
    reveals: (beat, target) => beat.kind === 'render-finished' && render(beat.render) === target,
    verdict: (beat, target) => beat.kind === 'render-scored' && render(beat.render) === target,
    subjects: (beat) => beat.kind === 'render-queued' ? beat.ids.map(render) : [],
  },
  lock: {
    topic: topicOf,
    question: (topic, { task, calls }) => questionFor(topic, task || calls.some((entry) => entry.running && entry.name === 'explore')),
    // the strength fader and the block painter are dragged, never clicked
    drag: '[data-forge$=":strength"], [data-forge$=":blocks"]',
  },
  hat: 'mining-helmet',
}
