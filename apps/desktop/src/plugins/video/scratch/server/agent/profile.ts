import { openVideo, pinTurnVideo } from './tools'
import type { ImageJob } from '~/lib/image-runs/types'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import type { ScratchView } from '../../contracts/types'
import type { VideoLimits } from '~/lib/video/h3-limits'
import { videoLimits } from '~/server/video/limits'
import { rowMediaUses } from '../../domain/row-place'
import { openingOf } from '../../domain/rows'
import type { ScratchPictureSetup } from '../context'
import { BRACES } from './tools'
import { binOf, lengthWords, mediaWord, pictureWord, problemsOfRow, rowLine, scratchService, scriptLine, stitchedOf, voiceWord, warningsOfRow, workLines } from './handles'

/** The values the profile's Instructions and State read (agent doc profiles/video-scratch): numbers and names only, never ids; empty ones are null. */
export function profileValues(view: ScratchView, jobs: readonly ImageJob[], limits: VideoLimits, pictures: ScratchPictureSetup | null = null) {
  const { session, media, takes } = view
  const work = workLines(view, jobs)
  const problems = session.rows.flatMap((row, index) => problemsOfRow(session, row, takes).map((problem) => `- Row ${index + 1}: ${problem}`))
  const warnings = session.rows.flatMap((row, index) => warningsOfRow(session, row, takes, limits.maxFrames).map((warning) => `- Row ${index + 1}: ${warning}`))
  const stitched = stitchedOf(media)
  return {
    h3test: session.kind === 'test' ? 'on' : null,
    // H3Test: the one video's prompt as the box holds it; its rows, bin and cast are not its words
    // H3Test: every video's prompt, the open one marked
    prompt: session.kind === 'test' ? session.rows.map((row, index) => `Video ${index + 1}${row.id === openVideo(session)?.id ? ' (active)' : ''}:\n${row.words.raw?.trim() || '(empty)'}`).join('\n\n') : null,
    session_name: session.name,
    canvas: `${session.video.size.width}×${session.video.size.height}`,
    length: lengthWords(session.video.seconds),
    max_seconds: lengthWords(limits.maxSeconds),
    ...BRACES,
    rows: session.kind === 'test' ? null : session.rows.map((row, index) => `- ${rowLine(view, row, index + 1, jobs)}`).join('\n') || null,
    pictures: binOf(media).filter((entry) => entry.item.origin.by !== 'stitch').map((entry) => {
      const used = rowMediaUses(session, entry.item.id).map((use) => `row ${use.row} ${use.role.replace('_', ' ')}${use.index === null ? '' : ` ${use.index + 1}`}`)
      return `- ${entry.item.kind === 'picture' ? pictureWord(entry) : mediaWord(entry)}${used.length ? ` — in ${used.join(', ')}` : ' — not in any row'}`
    }).join('\n') || null,
    cast: session.kind === 'test' ? null : session.cast.map((speaker) => `- ${voiceWord(speaker, 240)}`).join('\n') || null,
    script: scriptLine(session),
    picture_engine: session.kind === 'test' || !pictures ? null : pictureEngineLine(session, pictures),
    stitched: stitched ? mediaWord(stitched) : null,
    work: work.length ? work.join('\n') : null,
    rules: session.rules.map((rule) => `- ${rule.text}`).join('\n') || null,
    problems: problems.length ? problems.join('\n') : null,
    warnings: warnings.length ? warnings.join('\n') : null,
  }
}

/** The State's line on the picture setup scenes open on: engine and model by name and what a scene opens on, or why it cannot draw. */
function pictureEngineLine(session: ScratchView['session'], setup: ScratchPictureSetup): string {
  const opens = openingOf(session) === 'words' ? 'scenes open on words (the user\'s choice in /config), unless a row has a start picture' : 'every scene (row 1, each new scene) opens on a picture drawn with it before its first render'
  if (setup.problem || !setup.inference) return `Pictures: the picture setup (/config › Pictures, ${session.pictures.engine}${session.pictures.model ? ` · ${session.pictures.model}` : ''}) cannot draw: ${setup.problem ?? 'it could not be read'}. Tell the user; they fix it in /config › Pictures (an installed model). Until then no opening picture can be drawn.`
  const { inference, size } = setup
  return `Pictures: ${inference.definition.label} · ${inference.model.title ?? inference.model.name ?? 'its default model'}${size ? `, drawn at ${size.width}×${size.height}` : ''}; ${opens}.`
}

/**
 * Bit on Scratch: sees one session's string of rows, its pictures, takes and running work, and helps the user write the
 * prompts and drive the rows (agent doc profiles/video-scratch).
 */
export const videoScratchAgent: AgentProfileAdapter = {
  // `/sysprompt` and `/tools`: what this session overrides, read when each turn is prepared
  sessionOverrides: async (services, subjectId) => (await scratchService(services).view(subjectId))?.session.overrides ?? {},
  // through the session's own write queue and change events (the page's caches refresh)
  saveSessionOverrides: async (services, subjectId, next) => { await scratchService(services).change(subjectId, { kind: 'overrides', overrides: next }) },
  values: async (subject, services) => {
    const service = scratchService(services)
    const view = await service.view(subject.id)
    if (!view) throw new Error('This session no longer exists.')
    // H3Test: the running request's video is pinned before its first State, so the State and the tools name the same video
    const running = subject.messages.find((message) => message.role === 'user' && message.status === 'pending')
    if (running) pinTurnVideo(view.session, running.content, running.id)
    // a string's picture setup, resolved as it draws (the engine and model by name, or why it cannot draw)
    const pictures = view.session.kind === 'test' ? null : await service.pictureSetup(view.session.id).catch((error: unknown) => ({ inference: null, size: null, problem: error instanceof Error ? error.message : String(error) }))
    return profileValues(view, service.jobs(view.session.id), await videoLimits(), pictures)
  },
}
