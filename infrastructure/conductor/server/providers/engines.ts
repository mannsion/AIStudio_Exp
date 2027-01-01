import type { ProviderPlugin } from '../../contracts/plugins.ts'
import { PLUGIN_CONTRACT_VERSION } from '../../contracts/plugins.ts'
import { cancelComfyPrompt, executeComfyJob } from '../jobs/comfy.ts'
import { BlenderRejectedError, cancelBlenderJob, executeBlenderJob } from '../jobs/blender.ts'
import { AnatomyRejectedError, cancelAnatomyJob, executeAnatomyJob } from '../jobs/anatomy.ts'
import { cancelEngineJob, EngineRejectedError, executeEngineJob } from '../jobs/engine.ts'
import { cancelMediaJob, executeMediaJob, MediaRejectedError } from '../jobs/media.ts'

/**
 * Built-in local engine provider plugins, one per kind of job: ComfyUI work any card runs, ComfyUI video, and the media
 * service (a few FFmpeg jobs at once, `MEDIA_LANE_SETTINGS`). ComfyUI jobs run where the pool placed them (jobs/pool.ts).
 */

/** One ComfyUI executor for both kinds of ComfyUI work: it runs a job on the worker the pool gave it (`target`). */
function comfyEngine(id: string, jobLane: 'comfyui' | 'comfyui-video'): ProviderPlugin {
  return {
    contractVersion: PLUGIN_CONTRACT_VERSION,
    id,
    version: '1.0.0',
    kind: 'provider',
    capabilities: { dialect: null, auth: 'none', signIn: false, local: true, jobLane },
    engine: {
      async execute(input) {
        if (input.payload.kind !== 'comfyui') throw new Error(`${jobLane} lane received a non-comfyui payload.`)
        if (!input.target) throw new Error('No ComfyUI worker was given for this job.')
        return await executeComfyJob({ payload: input.payload, baseUrl: input.target, clear: input.clear, signal: input.signal, onPromptId: input.onPromptId, onProgress: input.onProgress, onPreview: input.onPreview })
      },
      async cancel(payload, handle, target) {
        if (payload.kind === 'comfyui' && typeof handle === 'string' && target) await cancelComfyPrompt(target, handle)
      },
      rejected: (error) => error instanceof Error && error.message.startsWith('ComfyUI rejected'),
    },
  }
}

export const comfyuiEngine: ProviderPlugin = comfyEngine('comfyui', 'comfyui')
export const comfyuiVideoEngine: ProviderPlugin = comfyEngine('comfyui-video', 'comfyui-video')

export const mediaEngine: ProviderPlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION,
  id: 'media',
  version: '1.0.0',
  kind: 'provider',
  capabilities: { dialect: null, auth: 'none', signIn: false, local: true, jobLane: 'media' },
  engine: {
    async execute(input) {
      if (input.payload.kind !== 'media') throw new Error('media lane received a non-media payload.')
      return await executeMediaJob({ jobId: input.jobId, payload: input.payload, signal: input.signal, onPromptId: input.onPromptId, onProgress: input.onProgress })
    },
    async cancel(payload, handle) {
      if (payload.kind === 'media' && typeof handle === 'string') await cancelMediaJob(payload.mediaUrl, handle)
    },
    rejected: (error) => error instanceof MediaRejectedError,
  },
}

export const engineEngine: ProviderPlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION,
  id: 'engine',
  version: '1.0.0',
  kind: 'provider',
  capabilities: { dialect: null, auth: 'none', signIn: false, local: true, jobLane: 'engine' },
  engine: {
    async execute(input) {
      if (input.payload.kind !== 'engine') throw new Error('engine lane received a non-engine payload.')
      return await executeEngineJob({ jobId: input.jobId, payload: input.payload, card: input.card ?? null, signal: input.signal, onPromptId: input.onPromptId, onProgress: input.onProgress, onPreview: input.onPreview })
    },
    async cancel(payload, handle) {
      if (payload.kind === 'engine' && typeof handle === 'string') await cancelEngineJob(handle)
    },
    rejected: (error) => error instanceof EngineRejectedError,
  },
}

/** The anatomy worker (infrastructure/anatomy): CPU geometry ops, one at a time, outputs as scratch descriptors like media. */
export const anatomyEngine: ProviderPlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION,
  id: 'anatomy',
  version: '1.0.0',
  kind: 'provider',
  capabilities: { dialect: null, auth: 'none', signIn: false, local: true, jobLane: 'anatomy' },
  engine: {
    async execute(input) {
      if (input.payload.kind !== 'anatomy') throw new Error('anatomy lane received a non-anatomy payload.')
      return await executeAnatomyJob({ jobId: input.jobId, payload: input.payload, signal: input.signal, onPromptId: input.onPromptId, onProgress: input.onProgress })
    },
    async cancel(payload, handle) {
      if (payload.kind === 'anatomy' && typeof handle === 'string') await cancelAnatomyJob(payload.anatomyUrl, handle)
    },
    rejected: (error) => error instanceof AnatomyRejectedError,
  },
}

export const blenderEngine: ProviderPlugin = {
  contractVersion: PLUGIN_CONTRACT_VERSION,
  id: 'blender',
  version: '1.0.0',
  kind: 'provider',
  capabilities: { dialect: null, auth: 'none', signIn: false, local: true, jobLane: 'blender' },
  engine: {
    async execute(input) {
      if (input.payload.kind !== 'blender') throw new Error('blender lane received a non-blender payload.')
      return await executeBlenderJob({ payload: input.payload, signal: input.signal, onPromptId: input.onPromptId, onProgress: input.onProgress })
    },
    async cancel(payload, handle) {
      if (payload.kind === 'blender' && typeof handle === 'string') await cancelBlenderJob(payload.blenderUrl, handle)
    },
    rejected: (error) => error instanceof BlenderRejectedError,
  },
}

export const ENGINE_PROVIDERS: ProviderPlugin[] = [comfyuiEngine, comfyuiVideoEngine, mediaEngine, engineEngine, blenderEngine, anatomyEngine]
