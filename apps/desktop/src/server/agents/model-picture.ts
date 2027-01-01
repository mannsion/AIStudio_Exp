import { Buffer } from 'node:buffer'
import type { AgentImage } from '../../../../../infrastructure/conductor/contracts/agents'
import type { AppPolicies } from '../../lib/policies/schema'
import { thumbnail } from '../image-runs/thumbnail'
import { isCompletePng, pngSize } from '../image-runs/png'

/**
 * A picture as it goes to a model: the PNG itself when its longest edge is within `agents.modelPictures.maxEdge`, else
 * shrunk to that edge (a JPEG at `jpegQuality`, or a PNG when it has transparency). Every place that hands a model a
 * picture (attachments, look/view tools, the rater, the picture judge) sends it through here: a second pass makes
 * 2016×1152 pictures and more, and sent whole they made requests of several megabytes that a local model server dropped
 * mid-answer, for no gain (a vision encoder reads a picture at well under that). Anything that is not a complete PNG goes
 * as it is.
 */
export function pictureForModel(bytes: Uint8Array, limits: AppPolicies['agents']['modelPictures'], mimeType = 'image/png'): AgentImage {
  if (mimeType === 'image/png' && isCompletePng(bytes)) {
    const size = pngSize(bytes)
    if (Math.max(size.width, size.height) > limits.maxEdge) {
      const small = thumbnail(bytes, limits.maxEdge, limits.jpegQuality)
      if (small) return { data: Buffer.from(small.bytes).toString('base64'), mimeType: small.type }
    }
  }
  return { data: Buffer.from(bytes).toString('base64'), mimeType }
}
