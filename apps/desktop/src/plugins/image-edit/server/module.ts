import type { AppPolicies } from '~/lib/policies/schema'
import { imageDetailServerCapability } from '~/lib/plugins/capabilities/image-detail'
import { imageEditServerCapability, type EditImageDescription, type EditImageReference } from '~/lib/plugins/capabilities/image-edit'
import { serverCapability, type PluginBackend, type PluginServerModule } from '~/server/plugins/backend'
import { parseDetailImageAttachment, parseEditImageAttachment } from '../contracts/attachments'
import { boardPage, detailPage } from '../contracts/paths'
import { imageEditAgent } from './agent/profile'
import { imageEditToolset } from './agent/tools'
import { editConversationStore } from './conversation-store'
import type { DetailConversationStore, EditConversationStore, ImageDetailBackend, ImageEditBackend } from './context'
import { imageDetailAgent } from './detail/agent/profile'
import { imageDetailToolset } from './detail/agent/tools'
import { createImageDetailServer } from './detail/detail-capability'
import { detailConversationStore } from './detail/detail-conversation-store'
import { detailJobs } from './detail/detail-jobs'
import { detailStore } from './detail/detail-store'
import { editJobs } from './edit-jobs'
import { editStore } from './edit-store'
import { importJobs } from './import/queue'
import { importStore } from './import/store'
import { pictureForModel } from '~/server/agents/model-picture'
import { createMakeBackend } from '../make/server/module'
import { imageScratchpad } from '../make/server/agent/profile'
import { imageSession } from '../make/server/agent/tools'
import { imageSessionsAgent } from '../make/server/agent/sessions-profile'
import { imageSessionsToolset } from '../make/server/agent/sessions-tools'

/** Edit's and Import's part of the Image plugin's backend (Bulk boards, Detail sessions, imports); `createImageBackend` adds Make's. */
export async function createImageEditBackend(
  source: ImageEditBackend = { store: editStore, jobs: editJobs, detail: { store: detailStore, jobs: detailJobs } }, policies?: AppPolicies,
  conversations: EditConversationStore = editConversationStore, detailConversations: DetailConversationStore = detailConversationStore,
): Promise<PluginBackend> {
  const store = policies ? await source.store.capture(policies) : source.store
  const jobs = source.jobs
  const conversation = policies ? await conversations.capture(policies) : conversations
  const detail: ImageDetailBackend = source.detail
    ? { store: policies ? await source.detail.store.capture(policies) : source.detail.store, jobs: source.detail.jobs }
    : { store: detailStore, jobs: detailJobs }
  const detailConversation = policies ? await detailConversations.capture(policies) : detailConversations

  /** One version's words and size; null when the board, stack or version is gone or has no picture. */
  async function describe(reference: EditImageReference): Promise<EditImageDescription | null> {
    const [board, stack] = await Promise.all([store.board(reference.boardId).catch(() => null), store.stack(reference.boardId, reference.stackId).catch(() => null)])
    const version = stack?.versions.find((item) => item.id === reference.versionId)
    if (!board || !stack || !version || version.status !== 'complete' || !version.image) return null
    return {
      boardName: board.name, stackName: stack.name, label: version.label, operation: version.operation,
      width: version.image.width, height: version.image.height, original: stack.original === version.id,
    }
  }
  const readImage = (reference: EditImageReference) => store.readImage(reference.boardId, reference.stackId, reference.versionId).catch(() => null)

  /** A Detail attachment's picture and its words: a version of the session's main picture, or one of its references. */
  async function detailPicture(value: unknown) {
    const item = parseDetailImageAttachment(value)
    const session = await detail.store.session(item.sessionId).catch(() => null)
    if (!session) return null
    if ('versionId' in item) {
      const version = session.versions.find((candidate) => candidate.id === item.versionId)
      if (!version || version.status !== 'complete' || !version.image) return null
      return {
        read: () => detail.store.readImage(item.sessionId, item.versionId),
        text: `session ${item.sessionId} ("${session.name}"), version ${item.versionId}: "${version.label}", ${version.operation}, ${version.image.width}×${version.image.height}${session.main === version.id ? ', the main picture' : ''}`,
      }
    }
    const reference = session.references.find((candidate) => candidate.id === item.referenceId)
    if (!reference) return null
    return {
      read: () => detail.store.readReferenceImage(item.sessionId, item.referenceId),
      text: `session ${item.sessionId} ("${session.name}"), reference ${item.referenceId} {{${reference.name}}}${reference.note ? ` (${reference.note})` : ''}, ${reference.image.width}×${reference.image.height}`,
    }
  }

  const detailServer = createImageDetailServer({
    store: detail.store,
    copy: async (ref) => {
      const [{ copyInto }, { activeFileStore }] = await Promise.all([import('~/server/pictures'), import('~/server/workspaces/session')])
      return copyInto(activeFileStore(), ref)
    },
  })

  return {
    id: 'image-edit', context: { store, jobs, detail, imports: { store: importStore, jobs: importJobs } } satisfies ImageEditBackend,
    subjects: [{
      kind: 'image-edit-board', label: 'Edit board', store: conversation, href: boardPage,
      job: async () => null, cancelWork: (id) => jobs.cancel(id), listWork: () => jobs.list(),
    }, {
      kind: 'image-detail-session', label: 'Detail session', store: detailConversation, href: detailPage,
      job: async () => null, cancelWork: (id) => detail.jobs.cancel(id), listWork: () => detail.jobs.list(),
    }],
    capabilities: [serverCapability(imageEditServerCapability, { describe, readImage }), serverCapability(imageDetailServerCapability, detailServer)],
    attachments: {
      'edit-image': {
        capability: imageEditServerCapability,
        async describe(value) {
          const item = parseEditImageAttachment(value)
          const found = await describe(item)
          return found
            ? `board ${item.boardId} ("${found.boardName}"), picture ${item.stackId} ("${found.stackName}"), version ${item.versionId}: "${found.label}", ${found.operation}, ${found.width}×${found.height}${found.original ? ', the original' : ''}`
            : `board ${item.boardId}, picture ${item.stackId}, version ${item.versionId}: no longer on the board`
        },
        async image(value, policies) {
          const item = parseEditImageAttachment(value)
          if (!await describe(item)) return null
          const bytes = await readImage(item)
          return bytes ? pictureForModel(bytes, policies.agents.modelPictures) : null
        },
      },
      'detail-image': {
        capability: imageDetailServerCapability,
        async describe(value) {
          const item = parseDetailImageAttachment(value)
          return (await detailPicture(item))?.text ?? `session ${item.sessionId}: that picture is no longer in the session`
        },
        async image(value, policies) {
          const found = await detailPicture(value)
          const bytes = found && await found.read().catch(() => null)
          return bytes ? pictureForModel(bytes, policies.agents.modelPictures) : null
        },
      },
    },
  }
}

/** The Image plugin's backend: Make's part and Edit's side by side in one context (`ImageEditBackend`, its `make` Make's). */
export async function createImageBackend(policies?: AppPolicies, parts: { edit?: PluginBackend; make?: PluginBackend } = {}): Promise<PluginBackend> {
  const [edit, make] = await Promise.all([parts.edit ?? createImageEditBackend(undefined, policies), parts.make ?? createMakeBackend(undefined, policies)])
  return {
    id: 'image-edit', context: { ...edit.context as ImageEditBackend, ...make.context as Pick<ImageEditBackend, 'make'> } satisfies ImageEditBackend,
    subjects: [...make.subjects, ...edit.subjects], capabilities: [...make.capabilities, ...edit.capabilities],
    attachments: { ...make.attachments, ...edit.attachments },
  }
}

export const imageEditServer: PluginServerModule = {
  id: 'image-edit',
  profiles: { 'image-scratchpad': imageScratchpad, 'image-sessions': imageSessionsAgent, 'image-edit': imageEditAgent, 'image-detail': imageDetailAgent },
  toolsets: [imageSession, imageSessionsToolset, imageEditToolset, imageDetailToolset],
  createBackend: (policies) => createImageBackend(policies),
}
