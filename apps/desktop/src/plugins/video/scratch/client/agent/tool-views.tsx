import { type ComponentType, useCallback } from 'react'
import type { MediaItem, ScratchView } from '../../contracts/types'
import type { ToolResultView, ToolSummary } from '~/components/agent-chat/turn-log'
import { plural } from '~/lib/format'
import { scratchMediaSrc, scratchTakeSrc } from '../api'
import { useCurrentScratchId, useScratchPart } from './scratch-session'

/**
 * How Bit's tool calls read in the turn log: one plain line each, and a poster or picture where a result is worth seeing (a take
 * that was rendered, the first frame that was made). Bit's results name rows and takes by number (no ids), so a view finds them
 * in the open session; one it cannot find any more (thrown away since) shows nothing, and the raw result stays underneath.
 */

type Json = Record<string, unknown>
const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''
const num = (value: unknown) => typeof value === 'number' ? value : null
const list = (value: unknown): Json[] => Array.isArray(value) ? value.filter((item): item is Json => Boolean(item) && typeof item === 'object') : []
const quoted = (value: unknown, max = 60) => { const text = str(value).replace(/\s+/g, ' ').trim(); return `“${text.length > max ? `${text.slice(0, max - 1)}…` : text}”` }
const takeOf = (input: Json) => input.take === undefined ? '' : `take ${str(input.take).replace(/^take[: ]*/i, '')}`
const pick = (running: boolean, doing: string, done: string) => running ? doing : done

const rowOf = (input: Json) => input.row === undefined ? 'a row' : `row ${str(input.row).replace(/^row[: ]*/i, '').replace(/^#/, '')}`

/** Bit's tool calls in plain words, by tool name. */
export const VIDEO_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  read_scratch: ({ input }) => input.row === undefined ? 'Looked at the whole string' : `Looked at ${rowOf(input)}`,
  add_row: ({ input, running }) => `${pick(running, 'Adding', 'Added')} a row${input.after !== undefined ? ` after ${rowOf({ row: input.after })}` : ''}${input.seconds !== undefined ? ` · ${str(input.seconds)} s` : ''}`,
  write_row: ({ input, running }) => `${pick(running, 'Writing', 'Wrote')} ${rowOf(input)}${input.seconds !== undefined ? ` · ${str(input.seconds)} s` : ''}${input.shot !== undefined ? `: ${quoted(input.shot, 50)}` : ''}`,
  cut_to: ({ input }) => `Cut ${rowOf(input)} to a new shot${input.at !== undefined ? ` at ${str(input.at)} s` : ''}`,
  uncut: ({ input }) => `Removed shot ${str(input.shot)} of ${rowOf(input)}`,
  set_speaker: ({ input }) => `Cast ${str(input.name) || str(input.id) || 'a voice'}${input.voice ? `: ${quoted(input.voice, 40)}` : ''}`,
  say: ({ input, running }) => `${pick(running, 'Writing', 'Wrote')} a line in ${rowOf(input)}${input.speaker ? ` for ${str(input.speaker)}` : ''}`,
  unsay: ({ input }) => `Removed line ${str(input.line)} of ${rowOf(input)}`,
  set_row: ({ input, running }) => `${pick(running, 'Setting up', 'Set up')} ${rowOf(input)}${input.seconds !== undefined ? ` · ${str(input.seconds)} s` : ''}${input.new_scene === true ? ' · new scene' : input.new_scene === false ? ' · continues' : ''}`,
  move_row: ({ input }) => `Moved ${rowOf(input)}${input.to !== undefined ? ` to place ${str(input.to)}` : ''}`,
  remove_row: ({ input }) => `Removed ${rowOf(input)}`,
  set_length: ({ input }) => `New rows run ${str(input.seconds)} s`,
  make_picture: ({ input, running }) => `${pick(running, 'Drawing', 'Drew')} ${rowOf(input)}'s opening picture${input.prompt ? `: ${quoted(input.prompt, 50)}` : ''}`,
  use_picture: ({ input }) => `Put ${str(input.item) || 'a picture'} on ${rowOf(input)}'s start`,
  render_row: ({ input, output, running }) => {
    const count = num(input.takes) ?? (Array.isArray(output?.takes) ? output.takes.length : 1)
    const numbers = list(output?.takes).map((take) => str(take.take)).filter(Boolean)
    return running ? `Rendering ${plural(count, 'take')} of ${rowOf(input)}` : numbers.length ? `Queued ${numbers.length === 1 ? `take ${numbers[0]}` : `takes ${numbers.join(', ')}`} of ${rowOf(input)}` : `Queued ${plural(count, 'take')} of ${rowOf(input)}`
  },
  choose_take: ({ input }) => `Chose ${takeOf(input) || 'a take'} for ${rowOf(input)}`,
  stitch: ({ running }) => running ? 'Stitching the string…' : 'Started the stitch',
  wait: ({ output, running }) => {
    if (running) return 'Waiting for the work…'
    const left = num(output?.running) ?? 0
    return left ? `Waited: ${left} still running` : 'Waited: finished'
  },
  cancel: ({ input }) => `Stopped ${takeOf(input) || 'the take'}`,
  delete_takes: ({ input }) => input.other_length === true ? 'Deleted the takes of the old length' : `Deleted ${takeOf(input) || `${rowOf(input)}'s takes`}`,
  apply_script: ({ output, running }) => running ? 'Laying out the script…' : output?.ok === true ? `Laid out the script on ${plural(num(output.rows) ?? 0, 'row')}` : 'Could not lay out the script',
  // the script writer: Bit's hand-off (Conductor's start and report tools) and the writer's own two tools
  write_script: ({ running }) => running ? 'The script writer is writing…' : 'The script writer wrote the script',
  script_report: ({ running }) => running ? 'Waiting for the script writer…' : 'Read the script writer\'s report',
  read_string: () => 'Read the string',
  plan_script: ({ output, running }) => running ? 'Planning the script…' : output?.ok === true ? `Planned the script: ${plural(num(output.rows) ?? 0, 'row')}` : `Plan sent back: ${plural(Array.isArray(output?.problems) ? output.problems.length : 0, 'problem')} to fix`,
  write_rows: ({ input, output, running }) => running ? `Writing rows from ${str(input.from) || '?'}…` : output?.ok === true ? `Wrote ${str(output.wrote)} (${str(output.written)})` : `Rows sent back: ${plural(Array.isArray(output?.problems) ? output.problems.length : 0, 'problem')} to fix`,
}

function Poster({ src, caption }: { src: string; caption: string }) {
  return <figure className="space-y-1">
    <img src={src} alt={caption} loading="lazy" className="max-h-40 rounded-md border border-border/70 object-cover" />
    <figcaption className="text-[10px] text-muted-foreground">{caption}</figcaption>
  </figure>
}

const selectTakes = (view: ScratchView | null) => view?.takes ?? []
const selectMedia = (view: ScratchView | null) => view?.media ?? []

/** The open session's takes, as the dock sees them (a run's progress does not redraw a view). */
function useOpenTakes() {
  const sessionId = useCurrentScratchId()
  return { sessionId, takes: useScratchPart(sessionId, selectTakes) ?? [] }
}

/** Ready takes' posters (`render_row` and `wait` list takes by number). */
const TakeView: ComponentType<{ output: Json; input: Json }> = ({ output }) => {
  const { sessionId, takes: all } = useOpenTakes()
  const numbers = list(output.takes).map((take) => num(take.take)).filter((value): value is number => value !== null)
  const takes = numbers.map((number) => all.find((take) => take.number === number && take.state === 'ready')).filter((take) => take !== undefined)
  if (!sessionId || !takes.length) return null
  return <div className="flex flex-wrap gap-2">{takes.slice(0, 4).map((take) =>
    <Poster key={take.id} src={scratchTakeSrc(sessionId, take.id, 'poster', {})} caption={`Take ${take.number}${take.seconds !== null ? ` · ${Math.round(take.seconds * 10) / 10} s` : ''}`} />)}</div>
}

/** `make_picture`, `use_picture`: the picture the row named opens on now, in the open string. */
const PictureView: ComponentType<{ output: Json; input: Json }> = ({ input }) => {
  const sessionId = useCurrentScratchId()
  const row = Number(String(input?.row ?? '1').replace(/^\s*(row\s*)?#?/i, '')) || 1
  const first = useScratchPart(sessionId, useCallback((view: ScratchView | null) => selectFirst(view, row), [row]))
  if (!sessionId || !first) return null
  return <Poster src={scratchMediaSrc(sessionId, first.id, { thumb: true })} caption={first.label} />
}
const selectFirst = (view: ScratchView | null, row: number): MediaItem | null => {
  const id = view?.session.rows[row - 1]?.first
  return id ? view?.media.find((item) => item.id === id && item.state === 'ready' && item.kind === 'picture') ?? null : null
}

export const VIDEO_TOOL_VIEWS: Record<string, ToolResultView> = {
  render_row: TakeView, wait: TakeView,
  make_picture: PictureView, use_picture: PictureView,
}
