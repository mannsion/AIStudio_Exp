import { imageEditBackend } from '../context'
import { boardInference } from '../board-setup'
import { EDIT_ENGINE, editInferenceConfig, editSetupWords } from '../../domain/edit-setup'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import type { EditQueueState, EditStackSummary } from '~/plugins/image-edit/contracts/types'

const ORIGIN_WORDS = { file: 'file', library: 'gallery', picture: 'picture', split: 'split' } as const

/** One stack as the State lists it. */
export function stackLine(stack: EditStackSummary): string {
  const size = stack.face ? `${stack.face.width}×${stack.face.height}` : 'no picture'
  const work = [stack.queued ? `${stack.queued} queued` : '', stack.failed ? `${stack.failed} failed` : ''].filter(Boolean).join(', ')
  return `- ${stack.id} "${stack.name}" · from ${ORIGIN_WORDS[stack.origin]} · ${size} · ${stack.versions} versions${stack.improved ? ` + ${stack.improved} improved` : ''}${work ? ` · ${work}` : ''}`
}

/** The queue as words, or null while it is idle. */
export function queueText(state: EditQueueState): string | null {
  if (!state.queued && !state.running.length && !state.failed) return null
  return `${state.running.length} running, ${state.queued} waiting${state.failed ? `, ${state.failed} failed` : ''}`
}

/** The edit agent: sees one board, its setup, its queue and its newest stacks, and edits them (agent doc profiles/image-edit). */
export const imageEditAgent: AgentProfileAdapter = {
  // the board's own changes (`/sysprompt`, `/tools`, rewritten sections), kept in its conversation document
  sessionOverrides: (services, subjectId) => readSubjectOverrides(services, 'image-edit-board', subjectId),
  saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, 'image-edit-board', subjectId, next),
  // the board's own setup, resolved on the Qwen-Image 2.1 engine (board-setup.ts)
  imageInference: (services, subjectId, docs) => boardInference(imageEditBackend(services).store, subjectId, docs),
  values: async (subject, services) => {
    const { store, jobs } = imageEditBackend(services)
    const policies = await services.policies()
    const board = await store.board(subject.id)
    if (!board) throw new Error('This board no longer exists.')
    // leftovers of a restart run again as soon as the agent starts a turn
    await jobs.resume(board.id)
    const stacks = await store.stacks(board.id)
    const queue = await jobs.state(board.id)
    const shown = stacks.slice(0, policies.edit.stateStacks)
    const rest = stacks.length - shown.length
    const workspace = await (await import('~/server/picture-setup/workspace')).workspacePictureLevels(EDIT_ENGINE)
    return {
      board_name: board.name, board_description: board.description || null,
      setup: editSetupWords(board.setup, editInferenceConfig(board.setup, workspace)),
      stack_count: String(stacks.length),
      version_count: String(stacks.reduce((sum, stack) => sum + stack.versions, 0)),
      queue: queueText(queue),
      stacks: shown.length ? [...shown.map(stackLine), ...(rest > 0 ? [`and ${rest} more: use images()`] : [])].join('\n') : null,
    }
  },
}
