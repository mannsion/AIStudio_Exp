import { imageDetailBackend } from '../../context'
import { detailInference } from '../detail-setup'
import { EDIT_ENGINE, editInferenceConfig, editSetupWords } from '../../../domain/edit-setup'
import { activeFileStore } from '~/server/workspaces/session'
import { readVision } from '~/server/vision'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import { DETAIL_TAG_EXAMPLES } from '~/plugins/image-edit/contracts/agent-docs'
import type { DetailQueueState, DetailSession, DetailVersion } from '~/plugins/image-edit/contracts/detail'
import { detailReferenceImage, detailVersionImage } from '~/plugins/image-edit/contracts/detail'
import { visionSummaryText, type VisionBox, type VisionRecord } from '~/lib/vision/types'

/** The most people and objects listed for one picture (the biggest first), so a crowded picture cannot flood the State. */
const VISION_ITEMS = 12

/** Where a box sits in the picture, in words ("upper left"): the agent points at "the man on the left" with it. */
function placeOf(box: VisionBox, image: { width: number; height: number }): string {
  const x = (box.x + box.width / 2) / image.width, y = (box.y + box.height / 2) / image.height
  const across = x < 0.34 ? 'left' : x > 0.66 ? 'right' : 'centre'
  const down = y < 0.34 ? 'upper' : y > 0.66 ? 'lower' : ''
  return `${down ? `${down} ` : ''}${across}`
}
const boxText = (box: VisionBox) => `x${Math.round(box.x)} y${Math.round(box.y)} ${Math.round(box.width)}×${Math.round(box.height)}`

/**
 * What vision found in a picture as the agent reads it: the summary line, then the people (left to right) and the objects
 * with where they are and their boxes in pixels. Without a finished record it says why there is none.
 */
export function visionText(record: VisionRecord | null, image: { width: number; height: number }): string {
  if (!record) return 'not analysed'
  if (record.state === 'pending') return 'being analysed'
  if (record.state === 'failed') return 'analysis failed'
  if (record.state === 'unavailable') return 'vision is off'
  const result = record.result
  const people = [...result.people].sort((a, b) => a.box.x - b.box.x).slice(0, VISION_ITEMS)
  const personLines = people.map((person, index) => {
    const parts = [person.face ? 'face' : '', person.hands.length ? `${person.hands.length} ${person.hands.length === 1 ? 'hand' : 'hands'}` : ''].filter(Boolean).join(', ')
    return `person ${index + 1}: ${placeOf(person.box, image)}, box ${boxText(person.box)}${parts ? ` (${parts})` : ''}`
  })
  const objects = result.objects.filter((item) => item.label !== 'person').sort((a, b) => b.box.width * b.box.height - a.box.width * a.box.height).slice(0, VISION_ITEMS)
  const objectLines = objects.map((item) => `${item.label}: ${placeOf(item.box, image)}, box ${boxText(item.box)}`)
  return [visionSummaryText(result), ...personLines, ...objectLines].join('; ')
}

/** A picture's vision as words; the picture's store path says which record. */
export async function visionOf(path: string, image: { width: number; height: number }): Promise<string> {
  return visionText(await readVision(activeFileStore(), path), image)
}

/** How many versions the main picture is from the original (0 for the original itself). */
export function lineageDepth(session: Pick<DetailSession, 'versions'>, versionId: string): number {
  let depth = 0
  let current = session.versions.find((version) => version.id === versionId)
  while (current?.parentId && depth <= session.versions.length) { depth++; current = session.versions.find((version) => version.id === current!.parentId) }
  return depth
}

/** The queue as words, or null while it is idle. */
export function queueText(state: DetailQueueState): string | null {
  if (!state.queued && !state.running.length && !state.failed) return null
  return `${state.running.length} running, ${state.queued} waiting${state.failed ? `, ${state.failed} failed` : ''}`
}

const sizeOf = (image: { width: number; height: number } | null) => image ? `${image.width}×${image.height}` : 'no picture'

/** One version as the State lists it. */
export function versionLine(session: Pick<DetailSession, 'main' | 'original'>, version: DetailVersion): string {
  const marks = [version.id === session.main ? 'main' : '', version.id === session.original ? 'original' : ''].filter(Boolean)
  return `- ${version.id} "${version.label}" · ${version.operation}${version.parentId ? ` of ${version.parentId.slice(0, 8)}` : ''} · ${version.status === 'complete' ? sizeOf(version.image) : version.status}${marks.length ? ` · ${marks.join(', ')}` : ''}${version.error ? ` · ${version.error}` : ''}`
}

/** The Detail agent: sees one session's main picture, references, queue and newest versions, and works on them (agent doc profiles/image-detail). */
export const imageDetailAgent: AgentProfileAdapter = {
  // the session's own changes (`/sysprompt`, `/tools`, rewritten sections), kept in its conversation document
  sessionOverrides: (services, subjectId) => readSubjectOverrides(services, 'image-detail-session', subjectId),
  saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, 'image-detail-session', subjectId, next),
  // the session's own setup, resolved on the Qwen-Image 2.1 engine like a board's (board-setup.ts)
  // the session's own setup on the Qwen-Image 2.1 engine (detail-setup.ts, as Bulk's boards resolve theirs)
  imageInference: (services, subjectId, docs) => detailInference(imageDetailBackend(services).store, subjectId, docs),
  values: async (subject, services) => {
    const { store, jobs } = imageDetailBackend(services)
    const policies = await services.policies()
    const session = await store.session(subject.id)
    if (!session) throw new Error('This Detail session no longer exists.')
    // leftovers of a restart run again as soon as the agent starts a turn
    await jobs.resume(session.id)
    const queue = await jobs.state(session.id)
    const main = session.versions.find((version) => version.id === session.main)
    const workspace = await (await import('~/server/picture-setup/workspace')).workspacePictureLevels(EDIT_ENGINE)
    const shown = [...session.versions].reverse().slice(0, policies.edit.stateStacks)
    const rest = session.versions.length - shown.length
    const references = await Promise.all(session.references.map(async (reference) =>
      `- {{${reference.name}}} · ${sizeOf(reference.image)}${reference.note ? ` · ${reference.note}` : ''} · ${await visionOf(detailReferenceImage(session.id, reference.id), reference.image)}`))
    return {
      ...DETAIL_TAG_EXAMPLES,
      session_name: session.name, session_description: session.description || null,
      setup: editSetupWords(session.setup, editInferenceConfig(session.setup, workspace)),
      main: main?.image ? `version ${main.id} "${main.label}", ${sizeOf(main.image)}, ${lineageDepth(session, main.id)} steps from the original` : null,
      main_vision: main?.image ? await visionOf(detailVersionImage(session.id, main.id), main.image) : null,
      reference_count: String(session.references.length),
      references: references.length ? references.join('\n') : null,
      version_count: String(session.versions.length),
      queue: queueText(queue),
      versions: shown.length ? [...shown.map((version) => versionLine(session, version)), ...(rest > 0 ? [`and ${rest} older: use session()`] : [])].join('\n') : null,
    }
  },
}
