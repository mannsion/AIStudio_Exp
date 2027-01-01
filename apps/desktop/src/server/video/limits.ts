import { DEFAULT_VIDEO_LIMITS, H3_DEFAULT_VRAM_GB, videoLimitsOf, type VideoLimits } from '~/lib/video/h3-limits'
import { readServiceConnections } from '../services/connections'
import { conductorSetup } from '../setup/client'

/**
 * The longest clip the video engine's card runs well: the GPU the video engine (`comfyui-video`, else `comfyui`) is assigned in
 * `app/services`, looked up by its NVIDIA UUID in Conductor's GPU inventory for its memory. A card that cannot be found (no
 * assignment, the inventory not ready) counts as 24 GB.
 */
export async function videoLimits(): Promise<VideoLimits> {
  try {
    const connections = await readServiceConnections()
    const dedicated = connections['comfyui-video']?.mode === 'local'
    const device = connections[dedicated ? 'comfyui-video' : 'comfyui']?.device
    if (!device || device.kind !== 'nvidia') return DEFAULT_VIDEO_LIMITS
    const { inventory } = await conductorSetup.gpus()
    const card = inventory?.devices.find((one) => one.id === device.id)
    return card ? videoLimitsOf(card.memoryMiB / 1024) : videoLimitsOf(H3_DEFAULT_VRAM_GB)
  } catch {
    return DEFAULT_VIDEO_LIMITS
  }
}
