import { h3TaskOf } from '~/lib/video/h3'
import type { MediaItem, ScratchDraft, ScratchSession, ScratchSummary, ScratchTake, ScratchVideo } from '../contracts/types'
import { scriptProgress } from './script'

/** Summaries the tree, the Scratch home and Bit read (plain words, no ids). */

/** The draft's task in the chip's words: "Text only · FL2VA", "First + last · FL2VA", "References · 3 subjects · Ref2VA". */
export function taskLabel(draft: ScratchDraft): string {
  const { parts } = draft
  if (h3TaskOf(parts) === 'references') {
    const subjects = parts.pictures.length
    const extras = [parts.videos.length ? `${parts.videos.length} video${parts.videos.length === 1 ? '' : 's'}` : '', parts.audios.length ? `${parts.audios.length} audio` : ''].filter(Boolean)
    return ['References', subjects ? `${subjects} subject${subjects === 1 ? '' : 's'}` : '', ...extras, 'Ref2VA'].filter(Boolean).join(' · ')
  }
  const what = parts.continueFrom ? 'Continues a clip'
    : parts.first && parts.last ? 'First + last' : parts.first ? 'First frame' : parts.last ? 'Last frame'
    : parts.guides.length ? 'Guides' : parts.audioAt ? 'Audio at a time' : 'Text only'
  return `${what} · FL2VA`
}

/** The canvas as the header shows it: "1344×768 · 16:9". */
export function canvasLabel(video: Pick<ScratchVideo, 'aspect' | 'size'>): string {
  return `${video.size.width}×${video.size.height}${video.aspect === 'custom' ? '' : ` · ${video.aspect}`}`
}

/** A take's name for people and Bit: "Take 3". */
export const takeName = (take: Pick<ScratchTake, 'number'>) => `Take ${take.number}`

/** Whether a take is still waiting or rendering. */
export const takeBusy = (take: Pick<ScratchTake, 'state'>) => take.state === 'queued' || take.state === 'running'

/** A session in the tree: its newest ready take's poster as the cover, else its first ready picture. */
export function summarize(session: ScratchSession, takes: readonly ScratchTake[], media: readonly MediaItem[]): ScratchSummary {
  const poster = [...takes].sort((a, b) => b.number - a.number).find((take) => take.state === 'ready' && take.files.poster)
  const picture = media.filter((item) => item.kind === 'picture' && item.state === 'ready' && item.file).sort((a, b) => a.createdAt - b.createdAt)[0]
  return {
    id: session.id, name: session.name, updatedAt: session.updatedAt, takes: takes.length,
    cover: poster ? { take: poster.id } : picture ? { media: picture.id } : null, kind: session.kind === 'test' ? 'test' : 'string',
  }
}

/**
 * What works for a session right now, in words with numbers, for Stop all and the line beside Bit's chat ("Writing the script: 15
 * of 40 rows · Auto: rendering row 7 of 40"); null when nothing does. `auto`: Scratch's Auto switch (the page's) or H3Test's run;
 * `bit`: Bit's turn or a request waiting for him.
 */
export function workLine(input: { session: Pick<ScratchSession, 'rows' | 'script'>; takes: readonly ScratchTake[]; media: readonly MediaItem[]; auto: boolean; bit: boolean }): string | null {
  const { session, takes, media, auto, bit } = input
  const parts: string[] = []
  const script = session.script
  const progress = script ? scriptProgress(script) : null
  if (bit) parts.push(progress?.left.length ? `Writing the script: ${progress.written} of ${progress.planned} rows` : 'Bit is working')
  const busy = takes.filter(takeBusy)
  const rowOf = (take: ScratchTake) => session.rows.findIndex((row) => row.id === take.rowId) + 1
  const running = busy.find((take) => take.state === 'running') ?? busy[0]
  if (running) {
    const number = rowOf(running)
    const queued = busy.length - 1
    parts.push(`${auto ? 'Auto: ' : ''}rendering ${number > 0 ? `row ${number} of ${session.rows.length}` : 'a take'}${queued ? `, ${queued} more queued` : ''}`)
  } else if (auto) parts.push('Auto is on')
  const making = media.filter((item) => item.state === 'running')
  const stitching = making.filter((item) => item.origin.by === 'stitch').length
  if (stitching) parts.push('stitching')
  if (making.length - stitching) parts.push(`making ${making.length - stitching} ${making.length - stitching === 1 ? 'item' : 'items'} for the bin`)
  if (!parts.length) return null
  const line = parts.join(' · ')
  return line[0]!.toUpperCase() + line.slice(1)
}
