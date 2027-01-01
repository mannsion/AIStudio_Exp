import { readServiceConnections } from '../services/connections'

/**
 * Where video work runs. The lane is always `comfyui-video` (video work). The service is the dedicated video engine
 * (`comfyui-video`) when its saved connection is local, else the image engine (`comfyui`, one GPU). Video runs only on that
 * service's card, so the app uploads videos and audio straight to it, makes sure it runs and frees it.
 */
export async function videoEngine(): Promise<{ lane: 'comfyui-video'; service: 'comfyui' | 'comfyui-video'; dedicated: boolean }> {
  const dedicated = (await readServiceConnections())['comfyui-video']?.mode === 'local'
  return { lane: 'comfyui-video', service: dedicated ? 'comfyui-video' : 'comfyui', dedicated }
}
