import { Clapperboard, Download, Eye, Film, Frame, Hourglass, ImagePlus, Layers, ListChecks, MapPin, Palette, PenLine, Play, Plus, Route, ScrollText, Search, Scissors, Shirt, SquarePen, Trash2, UserRound, type LucideIcon, Sparkles } from 'lucide-react'
import type { ToolSummary } from '~/components/agent-chat/turn-log'
import { plural } from '~/lib/format'

/**
 * How the Scripts agent's tool calls read in the turn log: one plain sentence each, in the past for what is done ("Wrote the script:
 * 3 scenes, 11 shots", "Drew June's side view"), "Queued …" for work that runs on, "Could not …" for a failure. Shots and scenes are
 * named by number, the World's things by name, never by id. A tool's own result adds counts where it has them.
 */

type Json = Record<string, unknown>
type Call = Parameters<ToolSummary>[0]

const str = (value: unknown) => typeof value === 'string' ? value.replace(/\s+/g, ' ').trim() : typeof value === 'number' && Number.isFinite(value) ? String(value) : ''
const num = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? value : null
const list = (value: unknown): unknown[] => Array.isArray(value) ? value : []
const cut = (text: string, max: number) => text.length > max ? `${text.slice(0, max - 1).trimEnd()}…` : text
const quoted = (value: unknown, max = 40) => `“${cut(str(value), max)}”`
const nameOf = (value: unknown, fallback = 'it') => cut(str(value), 28) || fallback
/** Someone's: "June’s". */
const whose = (value: unknown) => { const name = cut(str(value), 24); return name ? `${name}’s` : 'its' }
/** A shot or scene as the call named it: a number reads "shot 3", a name "shot “Counter”". */
const named = (what: string, value: unknown) => {
  const text = str(value).replace(new RegExp(`^${what}\\s*`, 'i'), '')
  return !text ? `a ${what}` : /^#?\d+$/.test(text) ? `${what} ${text.replace(/^#/, '')}` : `${what} “${cut(text, 28)}”`
}
const count = (value: unknown) => Array.isArray(value) ? value.length : num(value)
/** "3 scenes, 11 shots" from whichever of the two the result (or the call) counts. */
const tally = (scenes: number | null, shots: number | null) => [scenes !== null ? plural(scenes, 'scene') : '', shots !== null ? plural(shots, 'shot') : ''].filter(Boolean).join(', ')
/** Work that runs on after the call: "Queued …", "Queueing …" while the call runs, "Could not queue …" when it failed. */
const queued = ({ running, error }: Call, what: string) => `${running ? 'Queueing' : error ? 'Could not queue' : 'Queued'} ${what}`
/** The names in a list of names or of objects with a `name`. */
const namesOf = (value: unknown) => list(value).map((one) => typeof one === 'string' ? str(one) : str((one as Json | null)?.name)).filter(Boolean)
/** The first three names: "Lena, Marco and 3 more". */
const nameList = (names: string[]) => {
  const shown = names.slice(0, 3).map((one) => cut(one, 24)), more = names.length - shown.length
  return more > 0 ? `${shown.join(', ')} and ${more} more` : shown.length > 1 ? `${shown.slice(0, -1).join(', ')} and ${shown.at(-1)}` : shown[0] ?? 'things'
}
const VIEWS: Record<string, string> = { script: 'the Script', shots: 'the Shots', world: 'the World', timeline: 'the Timeline', focus: 'the shot' }
const KINDS: Record<string, string> = { character: 'character', outfit: 'outfit', object: 'object', place: 'place' }

/** What a make call is about: "June’s side view" / "the café’s wide plate". */
const drawingOf = (input: Json) => {
  const view = str(input.view).replace(/-/g, ' ')
  return `${whose(input.entity)}${view ? ` ${view} view` : ' drawing'}`
}

/** The agent's tool calls in plain words, by tool name. */
export const SCRIPTS_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  // core
  read_script: ({ input }) => input.scene !== undefined ? `Read ${named('scene', input.scene)}` : 'Read the script',
  read_shot: ({ input }) => `Read ${named('shot', input.shot)}`,
  show: ({ input }) => {
    const view = VIEWS[str(input.view)]
    return `Showed ${input.shot !== undefined ? named('shot', input.shot) : input.scene !== undefined ? named('scene', input.scene) : input.entity !== undefined ? nameOf(input.entity) : view ?? 'the page'}`
  },
  queue: ({ input, output, running }) => {
    if (str(input.action) === 'cancel' || str(input.action) === 'stop') return 'Stopped the work in the queue'
    const busy = count(output?.running) ?? count(output?.work)
    return busy ? `Looked at the queue · ${busy} running` : 'Looked at the queue'
  },
  // story
  plan: ({ input, output }) => {
    const steps = list(input.steps).length, added = list(input.add).length
    const done = list(input.done).map((one) => num(Number(str(one)))).filter((one): one is number => one !== null && one > 0)
    const removed = list(input.remove).map((one) => str(one)).filter(Boolean)
    const next = str(output?.next)
    const line = steps ? `Planned ${plural(steps, 'step')}`
      : added ? `Added ${plural(added, 'step')} to the plan`
      : done.length ? `Ticked off ${done.length === 1 ? 'step' : 'steps'} ${done.join(', ')}`
      : removed.length ? `Took step ${removed.join(', ')} off the plan`
      : list(input.undone).length ? 'Reopened a step of the plan'
      : 'Read the plan'
    return `${line}${next ? ` · next: ${cut(next, 40)}` : ''}`
  },
  note: ({ input }) => {
    const many = list(input.notes).length, removed = list(input.remove).length
    return str(input.text) ? `Noted ${quoted(input.text, 48)}`
      : many ? `Noted ${plural(many, 'thing')}`
      : removed ? (removed === 1 ? 'Dropped a note' : `Dropped ${removed} notes`)
      : input.replace !== undefined ? 'Changed a note'
      : 'Read the notes'
  },
  set_story: ({ input }) => str(input.logline) ? `Set the story: ${quoted(input.logline, 48)}` : str(input.style) ? 'Set the style' : 'Changed the story',
  add_scene: ({ input, output, draft, error }) => {
    if (draft) return draft.items.shots ? `Writing a scene · ${plural(draft.items.shots, 'shot')} so far` : 'Writing a scene'
    if (error || output?.ok === false) return `Could not add the scene${str(input.title) ? ` ${quoted(input.title, 32)}` : ''}`
    const shots = list(input.shots).length
    return `Added a scene${str(input.title) ? ` · ${quoted(input.title, 32)}` : ''}${shots ? ` · ${plural(shots, 'shot')}` : ''}`
  },
  set_scene: ({ input }) => `Changed ${named('scene', input.scene)}`,
  remove_scene: ({ input }) => `Removed ${named('scene', input.scene)}`,
  // world
  add_entity: ({ input, output, draft, error }) => {
    if (draft) return draft.items.entities ? `Adding to the World · ${draft.items.entities} so far` : 'Adding to the World'
    if (error || output?.ok === false) return 'Could not add to the World'
    const given = namesOf(input.entities), added = namesOf(output?.added), kept = namesOf(output?.kept)
    if (given.length || added.length > 1 || kept.length > 1) {
      const onlyKept = !given.length && !added.length && kept.length > 0
      return `${onlyKept ? 'Updated' : 'Added'} ${nameList(onlyKept ? kept : added.length ? added : given)} ${onlyKept ? 'in' : 'to'} the World`
    }
    if (!added.length && kept.length) return `Updated ${nameOf(kept[0])} in the World`
    return `Added ${KINDS[str(input.kind)] ?? 'a thing'} ${quoted(input.name, 24)} to the World`
  },
  set_entity: ({ input }) => `Changed ${nameOf(input.entity)}`,
  remove_entity: ({ input }) => `Removed ${nameOf(input.entity)} from the World`,
  add_appearance: ({ input }) => `Added ${whose(input.entity)} ${str(input.label) ? quoted(input.label, 24) : 'appearance'}`,
  set_appearance: ({ input }) => `Changed ${whose(input.entity)} ${str(input.appearance) ? quoted(input.appearance, 24) : 'appearance'}`,
  add_zone: ({ input }) => `Added the zone ${quoted(input.name, 24)} to ${nameOf(input.place, 'the place')}`,
  // shots
  add_shot: ({ input, output, draft, error }) => {
    if (draft) return draft.items.shots ? `Writing shots · ${draft.items.shots} so far` : 'Writing shots'
    if (error || output?.ok === false) return `Could not add the shots to ${named('scene', input.scene)}`
    const given = list(input.shots).length
    if (!given) return `Added a shot to ${named('scene', input.scene)}`
    const numbers = list(output?.added).map(num).filter((one): one is number => one !== null)
    if (!numbers.length) return output ? `Added ${plural(given, 'shot')} to ${named('scene', input.scene)}` : `Adding ${plural(given, 'shot')} to ${named('scene', input.scene)}`
    const low = Math.min(...numbers), high = Math.max(...numbers)
    return `Added ${low === high ? `shot ${low}` : `shots ${low}–${high}`} to ${named('scene', input.scene)}`
  },
  set_shot: ({ input }) => `Changed ${named('shot', input.shot)}`,
  set_events: ({ input, output }) => {
    if (input.append === true || input.append === 'true') return `Added to what happens in ${named('shot', input.shot)}`
    const events = count(output?.events) ?? count(input.events)
    return `Set what happens in ${named('shot', input.shot)}${events ? ` · ${plural(events, 'event')}` : ''}`
  },
  remove_shot: ({ input }) => `Removed ${named('shot', input.shot)}`,
  set_start: ({ input }) => `Set how ${named('scene', input.scene)} starts`,
  // make
  draw: ({ input, running, error }) => running ? `Drawing ${drawingOf(input)}` : error ? `Could not draw ${drawingOf(input)}` : `Drew ${drawingOf(input)}`,
  edit_drawing: ({ input, running, error }) => `${running ? 'Changing' : error ? 'Could not change' : 'Changed'} the drawing${str(input.instruction) ? ` · ${quoted(input.instruction)}` : ''}`,
  compose_frame: ({ input, running, error }) => {
    const frame = `the ${str(input.role) === 'last' ? 'last' : 'first'} frame of ${named('shot', input.shot)}`
    return running ? `Composing ${frame}` : error ? `Could not compose ${frame}` : `Composed ${frame}`
  },
  draw_sheet: ({ input, running, error }) => `${running ? 'Drawing' : error ? 'Could not draw' : 'Drawing'} ${whose(input.entity)} references`,
  discard_takes: ({ input, running, error }) => `${running ? 'Throwing out' : error ? 'Could not throw out' : 'Threw out'} the takes of ${named('shot', input.shots)}`,
  stitch_film: ({ running, error }) => `${running ? 'Stitching' : error ? 'Could not stitch' : 'Stitched'} the film`,
  finish_take: ({ input, running, error }) => `${running ? 'Finishing' : error ? 'Could not finish' : 'Finishing'} ${named('shot', input.shot)}${typeof input.op === 'string' ? ` (${input.op})` : ''}`,
  look: ({ input, running, error }) => {
    const what = `${named('shot', input.shot)}’s ${str(input.what) === 'frame' || str(input.what) === 'scene drawing' || str(input.kind) === 'scene' || str(input.what) === 'drawing' ? 'scene drawing' : 'take'}`
    return `${running ? 'Looking at' : error ? 'Could not look at' : 'Looked at'} ${what}`
  },
  judge: ({ input, output, running, error }) => {
    const what = `${named('shot', input.shot)}’s ${str(input.what) === 'frame' || str(input.what) === 'scene drawing' || str(input.kind) === 'scene' || str(input.what) === 'drawing' ? 'scene drawing' : 'take'}`
    if (running) return `Judging ${what}`
    if (error) return `Could not judge ${what}`
    const problem = str(list(output?.problems)[0])
    return `Judged ${what}: ${output?.ok === false || problem ? cut(problem || 'a problem', 60) : 'fine'}`
  },
  loras: ({ input, running, error }) => `${running ? 'Looking at' : error ? 'Could not list' : 'Looked at'} the installed ${str(input.kind) ?? ''} LoRAs`.replace('  ', ' '),
  adult_loras: ({ input, output, running, error }) => {
    if (input.picture === undefined && input.video === undefined) return running ? 'Looking at the adult LoRAs' : 'Looked at the adult LoRAs'
    const target = str(input.entity) ? `${whose(input.entity)} adult LoRAs` : 'the adult LoRAs'
    if (running) return `Setting ${target}`
    if (error || output?.ok === false) return `Could not set ${target}`
    const names = [...list(output?.picture), ...list(output?.video)].map((one) => cut(str(one).split('/').pop() ?? '', 32)).filter(Boolean)
    return `Set ${target}${names.length ? ` · ${names.join(', ')}` : ''}`
  },
  scout_models: ({ input, running, error }) => `${running ? 'Searching for' : error ? 'Could not search for' : 'Searched for'} ${str(input.query) ? quoted(input.query, 40) : 'models'}`,
  install_model: ({ input, running, error }) => `${running ? 'Installing' : error ? 'Could not install' : 'Installed'} ${quoted(input.ref, 48)}`,
  render: (call) => {
    const shots = list(call.input.shots).length || count(call.output?.takes) || 1
    return queued(call, `${plural(shots, 'shot')} to render${num(call.input.takes) && Number(call.input.takes) > 1 ? ` · ${call.input.takes} takes each` : ''}`)
  },
  // drive
  drive: ({ input }) => `Took the script on · ${quoted(input.goal, 48)}`,
  drive_status: () => 'Checked where the drive stands',
  hand_over: () => 'Gave the script back to you',
}

/** The icon of each tool's line in the turn log. */
/** The icon of each activity, by its kind: the tool's name in kebab case (`write-script`), as the tools record it. */
export const SCRIPTS_ACTIVITY_ICONS: Record<string, LucideIcon> = {
  'read-script': ScrollText, 'read-shot': Clapperboard, show: Eye, queue: Hourglass, wait: Hourglass,
  plan: ListChecks, note: PenLine, 'set-story': PenLine, 'add-scene': Plus, 'set-scene': SquarePen, 'remove-scene': Trash2,
  'add-entity': UserRound, 'set-entity': SquarePen, 'remove-entity': Trash2, 'add-appearance': Shirt, 'set-appearance': Palette, 'add-zone': MapPin,
  'add-shot': Plus, 'set-shot': SquarePen, 'set-events': ListChecks, 'remove-shot': Scissors, 'set-start': Layers,
  draw: ImagePlus, 'draw-sheet': ImagePlus, 'edit-drawing': Palette, 'compose-frame': Frame, render: Film, 'discard-takes': Trash2, 'finish-take': Sparkles, 'stitch-film': Film, look: Eye, judge: ListChecks, loras: Palette, 'adult-loras': Palette, search: Search, download: Download,
  drive: Route, 'drive-status': Play, 'hand-over': Play,
}
