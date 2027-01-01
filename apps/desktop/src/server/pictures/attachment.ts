import { parsePictureAttachment } from '~/lib/pictures/attachment'
import type { PictureMetadata } from '~/lib/pictures/types'
import { visionSummaryText } from '~/lib/vision/types'
import type { AgentAttachment } from '~/lib/agents/types'
import type { AgentImage } from '../../../../../infrastructure/conductor/contracts/agents'
import type { AppPolicies } from '~/lib/policies/schema'
import { pictureForModel } from '~/server/agents/model-picture'
import { readPicture } from './registry'

/** What a picture came from, in a few words. */
function originText(metadata: PictureMetadata): string {
  const origin = metadata.origin
  if (origin.by === 'imported') return `imported${origin.filename ? ` from ${origin.folder ? `${origin.folder}/` : ''}${origin.filename}` : ''}`
  return origin.by
}

/** One line on what the picture judge said: its score, and the caption cut to a sentence or two. */
function judgeText(metadata: PictureMetadata): string {
  const judge = metadata.judge
  if (!judge) return 'not judged'
  if (judge.state !== 'ready') return judge.state === 'pending' ? 'judging' : judge.state
  const caption = judge.caption.length > 240 ? `${judge.caption.slice(0, 237)}...` : judge.caption
  return `quality ${judge.quality.score}/10, ${caption}`
}

/** The words an agent gets for a picture: name, size, origin, and a line each for vision and the judge. */
export function describePicture(metadata: PictureMetadata): string {
  const vision = metadata.vision
  const seen = !vision ? 'not analysed' : vision.state === 'ready' ? visionSummaryText(vision.result) : vision.state === 'pending' ? 'analysing' : vision.state
  return `picture ${metadata.ref.source}:${metadata.ref.ref} "${metadata.label}", ${metadata.width}×${metadata.height}, ${originText(metadata)}; vision: ${seen}; judge: ${judgeText(metadata)}`
}

/**
 * The `picture` attachment kind's server side (the contract is src/lib/pictures/attachment.ts). It belongs to no plugin,
 * so the plugin backends treat it as built in; the store is the requesting workspace's.
 */
export const pictureAttachment = {
  async describe(value: AgentAttachment): Promise<string> {
    const item = parsePictureAttachment(value)
    const { activeFileStore } = await import('~/server/workspaces/session')
    const found = await readPicture(activeFileStore(), item).catch(() => null)
    return found ? describePicture(found.metadata) : `picture ${item.source}:${item.ref}: no longer there`
  },
  async image(value: AgentAttachment, policies: AppPolicies): Promise<AgentImage | null> {
    const item = parsePictureAttachment(value)
    const { activeFileStore } = await import('~/server/workspaces/session')
    const found = await readPicture(activeFileStore(), item).catch(() => null)
    return found ? pictureForModel(found.png, policies.agents.modelPictures) : null
  },
}
