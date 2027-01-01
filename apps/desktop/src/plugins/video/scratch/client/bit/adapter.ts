import { type Act, type BitAdapter, type Choreography, type Cue, type PresenceStep, type Rec, short } from '~/components/bit'
import { R } from '../rows/targets'
import type { ScratchTake } from '../../contracts/types'
import { diffScratch, type ScratchBeat, type ScratchStaged, takeWhere } from './diff'
import { questionFor, topicOf } from './lock'

type ScratchCue = Cue<ScratchStaged, ScratchBeat>
type Kind<K extends ScratchBeat['kind']> = Extract<ScratchBeat, { kind: K }>

/** Calls that take a while (takes render, the stitch joins): Bit works while they run. */
const LONG = new Set(['render_row', 'wait', 'make_picture', 'stitch', 'write_script'])

/** A number a call gives (a model may write it as text, or as "#2"). */
const count = (value: unknown): number | null => typeof value === 'number' && Number.isInteger(value) ? value : typeof value === 'string' && /^\s*#?\d+\s*$/.test(value) ? Number(value.replace('#', '')) : null
const waiting = (take: ScratchTake) => take.state === 'queued' || take.state === 'running'
const rowWords = (value: unknown) => count(value) ? `row ${count(value)}` : 'a row'

/** The row a call names by its number (`row`), else the last one. */
function rowFor(cue: ScratchCue, input: Rec) {
  const rows = cue.stage.target.session.rows
  const number = count(input.row)
  return (number ? rows[number - 1] : undefined) ?? rows.at(-1) ?? null
}
const atRow = (action: PresenceStep['action'], target: (rowId: string) => string) => (input: Rec, cue: ScratchCue): PresenceStep | null => {
  const row = rowFor(cue, input)
  return row ? { action, target: target(row.id), fallback: R.row(row.id) } : { action: 'look', target: R.rows, fallback: R.timeline }
}

/** The take a call names (by number), else the newest one still waiting or running, else the newest. */
function takeFor(cue: ScratchCue, input: Rec): ScratchTake | null {
  const takes = cue.stage.target.takes
  const number = count(input.take)
  if (number) return takes.find((take) => take.number === number) ?? null
  const newest = (list: ScratchTake[]) => [...list].sort((a, b) => b.number - a.number)[0] ?? null
  return newest(takes.filter(waiting)) ?? newest(takes)
}

/**
 * What each Scratch tool carries, wears and says when it starts, and where it looks. Targets are `data-scratch` ids on the
 * page's elements (contracts/targets.ts `T` for the header and a take's card and run, rows/targets.ts `R` for the rows, the stitch
 * and the timeline). What a step shows is decided by the session's changes (diff.ts), never by a tool call's result.
 */
const ACT: Record<string, Act<ScratchStaged, ScratchBeat>> = {
  read_scratch: { gear: 'binoculars', line: () => 'Reading the string', step: atRow('look', R.row) },
  add_row: { gear: 'wrench', line: () => 'Adding a row to the string' },
  write_prompt: { gear: 'brush', line: () => 'Writing the prompt' },
  write_section: { gear: 'brush', line: () => 'Rewriting part of the prompt' },
  set_line: { gear: 'brush', line: () => 'Writing a line' },
  remove_line: { gear: 'brush', line: () => 'Cutting a line' },
  new_video: { gear: 'wrench', line: () => 'Continuing into a new video' },
  open_video: { gear: 'wrench', line: () => 'Switching videos' },
  start_auto: { gear: 'wrench', line: () => 'Switching Auto on' },
  redo_from: { gear: 'clapperboard', line: (input) => `Replanning from video ${input.video ?? 1}` },
  stop_auto: { gear: 'wrench', line: () => 'Switching Auto off' },
  run_status: { gear: 'camera', line: () => 'Checking the run' },
  use_reference: { gear: 'camera', line: (input) => `A reference for video ${input.video ?? 1}` },
  write_row: { gear: 'brush', line: (input) => `Writing ${rowWords(input.row)}` },
  cut_to: { gear: 'brush', line: (input) => `Cutting ${rowWords(input.row)} to a new shot` },
  uncut: { gear: 'scissors', line: (input) => `Taking a cut out of ${rowWords(input.row)}` },
  set_speaker: { gear: 'brush', hat: 'headphones', line: () => 'Casting a voice' },
  say: { gear: 'brush', hat: 'headphones', line: () => 'Writing a line' },
  unsay: { gear: 'scissors', hat: 'headphones', line: () => 'Cutting a line' },
  set_row: { gear: 'wrench', line: (input) => `Setting up ${rowWords(input.row)}` },
  move_row: { gear: 'wrench', line: (input) => `Moving ${rowWords(input.row)}` },
  remove_row: { gear: 'scissors', line: (input) => `Cutting ${rowWords(input.row)} out` },
  set_length: { gear: 'clipboard', line: (input) => typeof input.seconds === 'number' ? `New rows to ${input.seconds} s` : 'Changing the length new rows start with' },
  make_picture: { gear: 'camera', line: (input) => `Drawing ${rowWords(input.row)}'s opening picture`, step: atRow('look', R.first) },
  use_picture: { gear: 'camera', line: (input) => `Putting a picture on ${rowWords(input.row)}'s start` },
  place: {
    gear: 'camera', line: (input) => `Placing ${typeof input.item === 'string' || typeof input.item === 'number' ? `#${String(input.item).replace('#', '')}` : 'an item'} in ${rowWords(input.row)}`,
    step: (input, cue) => atRow('pin', (rowId) => input.role === 'first' ? R.first(rowId) : input.role === 'last' ? R.last(rowId) : input.role === 'guide' ? R.guides(rowId) : ['picture', 'video', 'audio'].includes(String(input.role)) ? R.refs(rowId) : R.row(rowId))(input, cue),
  },
  unplace: { gear: 'scissors', line: (input) => `Taking an input out of ${rowWords(input.row)}`, step: atRow('look', (rowId) => R.row(rowId)) },
  move_guide: { gear: 'wrench', line: (input) => `Moving a guide in ${rowWords(input.row)}`, step: atRow('drag', R.guides) },
  render_row: { gear: 'clapperboard', line: (input) => count(input.takes) && count(input.takes)! > 1 ? `Rolling ${count(input.takes)} takes of ${rowWords(input.row)}` : `Rolling ${rowWords(input.row)}!` },
  choose_take: { gear: 'glasses', line: (input) => `Choosing take ${count(input.take) ?? ''} for ${rowWords(input.row)}`.replace('  ', ' ') },
  stitch: { gear: 'scissors', line: () => 'Stitching the string', step: () => ({ action: 'press', target: R.stitch, fallback: R.timeline }) },
  // he sits beside the running take's card with popcorn a while, then waits for it in his dock
  wait: {
    gear: 'popcorn', state: 'watch', line: () => 'Waiting on the work',
    step: (input, cue) => { const take = takeFor(cue, input); return take ? { action: 'watch', target: `take:${take.id}`, fallback: take.rowId ? R.row(take.rowId) : R.rows } : { action: 'look', target: R.rows, fallback: R.timeline } },
  },
  cancel: { gear: 'clipboard', line: (input) => count(input.take) ? `Stopping take ${count(input.take)}` : 'Stopping the take' },
  delete_takes: { gear: 'scissors', line: (input) => input.other_length === true ? 'Clearing the takes of the old length' : count(input.take) ? `Deleting take ${count(input.take)}` : `Deleting ${rowWords(input.row)}'s takes` },
  apply_script: { gear: 'wrench', line: () => 'Laying out the script', step: () => ({ action: 'look', target: R.rows, fallback: R.timeline }) },
  // the script writer works beside him: he waits on it with his clipboard
  write_script: { gear: 'clipboard', state: 'watch', line: () => 'The writer is writing the script' },
  script_report: { gear: 'clipboard', line: () => 'Reading the script' },
}

/** What to spread onto a step so it lands several beats that came together. */
function landAll(beats: ScratchBeat[], cue: ScratchCue): Pick<PresenceStep, 'onStart' | 'onCommit'> {
  const hooks = beats.map((beat) => cue.lands(beat))
  return { onStart: () => { for (const hook of hooks) hook.onStart?.() }, onCommit: (progress) => { for (const hook of hooks) hook.onCommit?.(progress) } }
}

/** Takes queued together (variations): one clap at the row's Render button lands all their cards, then Bit goes to look at the first. */
function clap(beats: Kind<'take-queued'>[], cue: ScratchCue): Choreography {
  const [first] = beats
  const render = first.row ? R.render(first.row) : R.rows
  return {
    id: first.id, gear: 'clapperboard', state: 'idle', line: beats.length > 1 ? `Rolling ${beats.length} takes` : null,
    steps: [
      { action: 'clap', target: render, fallback: first.row ? R.row(first.row) : R.rows, label: 'Action!', ...landAll(beats, cue) },
      { action: 'look', ...takeWhere(first) },
    ],
  }
}

/** How each change of the session is acted out, landing at its moment. */
function performance(beat: ScratchBeat, cue: ScratchCue): Choreography | null {
  const make = (gear: Choreography['gear'], line: string | null, step: PresenceStep, hat?: Choreography['hat']): Choreography => ({ id: beat.id, gear, hat, state: 'idle', line, steps: [{ ...step, ...cue.lands(beat) }] })
  switch (beat.kind) {
    case 'row-added': return make('wrench', `Row ${beat.number}`, { action: 'look', target: R.row(beat.row), fallback: R.rows })
    case 'row-removed': return make('scissors', `Cutting row ${beat.number} out`, { action: 'toss', target: R.row(beat.row), fallback: R.rows, label: `Row ${beat.number}` })
    case 'words': return make('brush', null, { action: 'pin', target: beat.target, fallback: beat.fallback }, beat.sound ? 'headphones' : undefined)
    case 'lines': return make('brush', null, { action: 'pin', target: R.line(beat.row, beat.index), fallback: R.prompt(beat.row) }, 'headphones')
    case 'raw': return make('brush', beat.set ? 'Writing the prompt by hand' : 'Back to the fields', { action: 'pin', target: R.sent(beat.row), fallback: R.prompt(beat.row) })
    case 'row-setup': return make('wrench', { seconds: 'A new length', seed: 'Setting the seed', audio: 'Setting the sound', refs: 'Setting the pictures' }[beat.part], { action: 'twist', target: beat.target, fallback: beat.fallback })
    case 'first': return make('camera', beat.media ? `${short(beat.label, 22)} for the first frame` : 'Clearing the first frame', { action: 'flash', target: R.first(beat.row), fallback: R.row(beat.row) })
    case 'take-ready': return make('camera', null, { action: 'flash', ...takeWhere(beat) })
    case 'take-failed': return make('bent-wrench', `Take ${beat.number} didn't make it`, { action: 'shrug', ...takeWhere(beat) })
    case 'take-deleted': return make('scissors', null, { action: 'toss', ...takeWhere(beat), label: `Take ${beat.number}` })
    case 'chosen': return make(null, beat.number ? `Take ${beat.number} it is` : null, { action: 'cheer', target: `take:${beat.take}`, fallback: R.player(beat.row), label: 'Chosen!' }, 'party-hat')
    case 'stitch-started': return make('scissors', 'Stitching the string', { action: 'press', target: R.stitch, fallback: R.timeline })
    case 'stitched': return make('film-reel', 'The string is stitched', { action: 'flash', target: R.stitch, fallback: R.timeline })
    case 'stitch-failed': return make('bent-wrench', 'The stitch failed', { action: 'shrug', target: R.stitch, fallback: R.timeline })
    default: return null
  }
}

/** Bit on the video scratchpad, in his headphones: he acts out the session's own changes (diff.ts) as his turn makes them,
 * looks in on a take's card while it renders and waits for it in his dock, and guards the page while he works. */
export const SCRATCH_BIT: BitAdapter<ScratchStaged, ScratchBeat> = {
  attribute: 'data-scratch',
  diff: diffScratch,
  together: (first, next) => first.kind === 'take-queued' && next.kind === 'take-queued',
  perform: (beats, cue) => {
    const [first] = beats
    if (first.kind === 'take-queued') return clap(beats.filter((beat): beat is Kind<'take-queued'> => beat.kind === 'take-queued'), cue)
    return performance(first, cue)
  },
  acts: ACT,
  long: LONG,
  lock: {
    // Scratch is never locked: the user keeps the page while Bit works
    off: true,
    topic: topicOf,
    question: (topic, cue) => questionFor(topic, cue),
    // the players, the timeline's segments, the live run rings and tabs only change what the user looks at
    free: '[data-scratch^="row-player:"] video, [data-scratch^="run:"], [data-scratch^="segment:"], [data-scratch="timeline"], [role="tab"]',
    phrases: {
      strip: 'Bit is working the string. Talk to him in his dock; look around freely, and change anything to take over.',
      label: 'Bit is making a clip',
      keepLines: ['Thanks — back to the string.', 'Rolling on.', 'Okay, back to it.'],
    },
  },
  hat: 'headphones',
}
