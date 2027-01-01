import type { AppPolicies } from '~/lib/policies/schema'
import { imageLibraryServerCapability } from '~/lib/plugins/capabilities/image-library'
import { serverCapability, type PluginBackend } from '~/server/plugins/backend'
import { excerpt } from '~/server/agents/tools'
import { parseScratchImageAttachment } from '../contracts/attachments'
import type { MakeBackend } from './context'
import { imageSessionStore } from './session-store'
import { scratchJobs } from './session-jobs'
import { sessionsAgentStore, type SessionsAgentStore } from './sessions-agent-store'
import { pictureForModel } from '~/server/agents/model-picture'
import { MAKE_HOME, makeSessionPage } from '../../contracts/paths'

/**
 * Image › Make's part of the Image plugin's backend (server/module.ts puts it beside Edit's): its context under `make`, the
 * image-session and image-library subjects, the `image-library@1` server capability and the `scratch-image` attachments.
 */

export async function createMakeBackend(source: MakeBackend = { images: imageSessionStore, scratchJobs }, policies?: AppPolicies, sessionsAgent: SessionsAgentStore = sessionsAgentStore): Promise<PluginBackend> {
  const images = policies ? await source.images.capture(policies) : source.images
  const conversation = policies ? await sessionsAgent.capture(policies) : sessionsAgent
  return {
    id: 'image-edit', context: { make: { images, scratchJobs: source.scratchJobs } satisfies MakeBackend },
    subjects: [
      { kind: 'image-session', label: 'Image session', store: images, href: makeSessionPage, job: source.scratchJobs.get, cancelWork: source.scratchJobs.cancel, listWork: source.scratchJobs.list },
      // The sessions agent's one subject: the workspace's Make sessions, shown on Make's sessions page; it runs no images itself.
      { kind: 'image-library', label: 'Image sessions', store: conversation, href: () => MAKE_HOME, job: async () => null, cancelWork: async () => {}, listWork: () => [] },
    ],
    capabilities: [serverCapability(imageLibraryServerCapability, { metadata: images.metadata, readImage: images.readImage, search: images.images })],
    attachments: { 'scratch-image': {
      capability: imageLibraryServerCapability,
      async describe(value, policy) {
        const item = parseScratchImageAttachment(value)
        const meta = await images.metadata(item.sessionId, item.imageId).catch(() => null)
        return meta?.status === 'complete'
          ? `session ${item.sessionId} ("${meta.session.name}"), image ${item.imageId}: "${meta.label}", ${meta.image?.width}×${meta.image?.height}${meta.tags.length ? `, tags: ${meta.tags.join(', ')}` : ''}. ${meta.origin.by === 'upload' ? `Uploaded by the user (${meta.origin.filename}); no prompt.` : `Prompt: "${excerpt(meta.prompt, policy.agents.attachmentPromptExcerpt)}"`}`
          : `session ${item.sessionId}, image ${item.imageId}: no longer in the image library`
      },
      async image(value, policies) {
        const item = parseScratchImageAttachment(value)
        const meta = await images.metadata(item.sessionId, item.imageId).catch(() => null)
        if (meta?.status !== 'complete' || !meta.image) return null
        const bytes = await images.readImage(item.sessionId, item.imageId).catch(() => null)
        if (!bytes) return null
        return pictureForModel(bytes, policies.agents.modelPictures, meta.image.type)
      },
    } },
  }
}
