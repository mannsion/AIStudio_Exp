import { cancelComfyJob, fetchComfyOutput, followComfyJob, submitComfyJob } from '~/server/comfy/client'
import type { EngineInput, EngineRun } from '~/server/engine-lane/run'
import { publish } from '~/server/events/bus'
import { ensureSupportStage, type SupportProgress } from '~/server/image-runs/support'
import { processSingleton } from '~/server/process-singleton'
import type { SoundClipOperation, SoundLiveJob } from '../contracts/types'
import { reportSoundModelUse } from './models'
import { newSoundId } from './store'

/**
 * Process-singleton live run coordinator for Sound jobs:
 * - Serializes work per session so two simultaneous runs never clobber one session
 * - Fetches any missing Weightroom manifest stages with real-time byte progress
 * - Submits `AIStudioQwen3TTSRun` onto Conductor's `comfyui` GPU queue so BOTH `comfyui` and `comfyui-video`
 *   containers run Qwen3-TTS on whichever GPU is free
 * - Publishes real-time `SoundLiveJob` snapshots on backplane `plugin.state` (`plugin: 'sound'`, `key: sessionId`)
 * - Supports clean per-session and per-workspace cancellation (`AbortController` -> `cancelComfyJob`)
 */

export type SoundEngineRequest = {
  jobId: string
  workspaceId: string
  engine: string
  tool: string
  card: EngineRun['card']
  label: string
  args: Record<string, unknown>
  inputs: readonly EngineInput[]
  signal: AbortSignal
  onProgress: (progress: { stage: string; value: number; max: number }) => void
}

export type SoundEngineExecution = {
  result: Record<string, unknown>
  files: Record<string, Uint8Array>
}

export type SoundRunnerDeps = {
  ensureStage: (label: string, stage: string, signal: AbortSignal, report: (progress: SupportProgress) => void) => Promise<void>
  runEngine: (request: SoundEngineRequest) => Promise<SoundEngineExecution>
  publishState: (workspaceId: string, sessionId: string, state: SoundLiveJob | null) => void
  reportModelUse: (viewPaths: readonly string[]) => void
}

function collectReferencedFiles(result: Record<string, unknown>): string[] {
  const names: string[] = []
  const gather = (obj: unknown) => {
    if (!obj || typeof obj !== 'object') return
    if (Array.isArray(obj)) { for (const item of obj) gather(item); return }
    for (const [key, value] of Object.entries(obj)) {
      if ((key === 'file' || key === 'exportFile') && typeof value === 'string' && value.trim() && !names.includes(value.trim())) {
        names.push(value.trim())
      } else if (value && typeof value === 'object') {
        gather(value)
      }
    }
  }
  gather(result)
  return names
}

async function runViaComfyPool(request: SoundEngineRequest): Promise<SoundEngineExecution> {
  const uploads: { name: string; bytes: Uint8Array }[] = []
  const uploadNames: string[] = []
  const nodeInputs: Record<string, unknown> = {
    tool: request.tool,
    args_json: JSON.stringify(request.args ?? {}),
    output_prefix: request.jobId.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 64),
  }
  for (const item of request.inputs) {
    if ('bytes' in item && uploads.length < 16) {
      const idx = uploads.length
      uploads.push({ name: item.name, bytes: item.bytes })
      uploadNames.push(item.name)
      nodeInputs[`upload_${idx}`] = { __upload: item.name }
    }
  }
  nodeInputs.upload_names_json = JSON.stringify(uploadNames)
  const graph = {
    '1': {
      class_type: 'AIStudioQwen3TTSRun',
      inputs: nodeInputs,
    },
  }
  const cancel = () => { void cancelComfyJob(request.jobId, request.workspaceId) }
  request.signal.addEventListener('abort', cancel, { once: true })
  try {
    await submitComfyJob({
      jobId: request.jobId,
      workspaceId: request.workspaceId,
      lane: 'comfyui',
      graph,
      images: uploads,
      output: { node: '1', kind: 'aistudio_sound', many: true },
      labels: { '1': request.label },
    })
    const record = await followComfyJob(request.jobId, request.workspaceId, request.signal, request.onProgress)
    if (record.state === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
    if (record.state === 'failed') throw new Error(record.error?.trim() || 'Qwen3-TTS job failed in ComfyUI.')
    if (record.state !== 'done') throw new Error(`Qwen3-TTS job ended in state ${record.state}.`)

    const resultBytes = await fetchComfyOutput(request.jobId, request.workspaceId, 60_000, { index: 0 })
    const result = JSON.parse(new TextDecoder().decode(resultBytes)) as Record<string, unknown>
    const names = collectReferencedFiles(result)
    const files: Record<string, Uint8Array> = {}
    for (const [idx, name] of names.entries()) {
      files[name] = await fetchComfyOutput(request.jobId, request.workspaceId, 60_000, { index: idx + 1 })
    }
    return { result, files }
  } finally {
    request.signal.removeEventListener('abort', cancel)
  }
}

const defaultDeps: SoundRunnerDeps = {
  ensureStage: (label, stage, signal, report) => ensureSupportStage(label, stage, signal, report),
  runEngine: runViaComfyPool,
  publishState: (workspaceId, sessionId, state) => {
    if (workspaceId && !workspaceId.startsWith('disk:')) {
      const scope = workspaceId.startsWith('workspace:') ? workspaceId as `workspace:${string}` : `workspace:${workspaceId}` as const
      publish(scope, 'plugin.state', { plugin: 'sound', key: sessionId, state })
    }
  },
  reportModelUse: (paths) => reportSoundModelUse(paths),
}

type ActiveRun = {
  job: SoundLiveJob
  controller: AbortController
}

type RunnerState = {
  active: Map<string, ActiveRun>
  queues: Map<string, Promise<unknown>>
}

const stateKey = (workspaceId: string, sessionId: string) => `${workspaceId}\n${sessionId}`

export type SoundRunner = ReturnType<typeof createSoundRunner>

export function createSoundRunner(deps: Partial<SoundRunnerDeps> = {}, sharedState?: RunnerState) {
  const resolved: SoundRunnerDeps = { ...defaultDeps, ...deps }
  const state: RunnerState = sharedState ?? { active: new Map(), queues: new Map() }

  function emit(workspaceId: string, sessionId: string, job: SoundLiveJob | null) {
    resolved.publishState(workspaceId, sessionId, job)
  }

  function updateJob(workspaceId: string, sessionId: string, patch: Partial<SoundLiveJob>) {
    const key = stateKey(workspaceId, sessionId)
    const entry = state.active.get(key)
    if (!entry) return
    entry.job = { ...entry.job, ...patch }
    emit(workspaceId, sessionId, entry.job)
  }

  async function execute<T>(input: {
    workspaceId: string
    sessionId: string
    operation: SoundClipOperation
    engineLabel: string
    engineContainer: string
    tool: string
    card: EngineRun['card']
    label: string
    stages: readonly string[]
    usedModelPaths?: readonly string[]
    args: Record<string, unknown>
    inputs: readonly EngineInput[]
    signal?: AbortSignal
    onDone: (execution: SoundEngineExecution) => Promise<T>
    onEnded?: (status: 'error' | 'cancelled', error: string | null) => Promise<void>
  }): Promise<T> {
    const key = stateKey(input.workspaceId, input.sessionId)
    const prev = state.queues.get(key) ?? Promise.resolve()

    const run = prev.catch(() => {}).then(async () => {
      const controller = new AbortController()
      const onCallerAbort = () => controller.abort()
      input.signal?.addEventListener('abort', onCallerAbort, { once: true })
      if (input.signal?.aborted) controller.abort()

      const jobId = `sound-${newSoundId()}`
      const initial: SoundLiveJob = {
        id: jobId,
        sessionId: input.sessionId,
        operation: input.operation,
        running: true,
        phase: input.stages.length ? 'preparing' : 'queued',
        stage: input.stages.length ? `Checking ${input.engineLabel} models in Weightroom…` : input.label,
        progress: null,
        startedAt: Date.now(),
        finishedAt: null,
        error: null,
      }
      state.active.set(key, { job: initial, controller })
      emit(input.workspaceId, input.sessionId, initial)

      try {
        for (const stage of input.stages) {
          controller.signal.throwIfAborted()
          await resolved.ensureStage(input.engineLabel, stage, controller.signal, (support) => {
            updateJob(input.workspaceId, input.sessionId, {
              phase: 'preparing',
              stage: support.stage,
              progress: support.progress,
            })
          })
        }

        controller.signal.throwIfAborted()
        updateJob(input.workspaceId, input.sessionId, {
          phase: 'running',
          stage: input.label,
          progress: null,
        })

        if (input.usedModelPaths?.length) {
          resolved.reportModelUse(input.usedModelPaths)
        }

        const execution = await resolved.runEngine({
          jobId,
          workspaceId: input.workspaceId,
          engine: input.engineContainer,
          tool: input.tool,
          card: input.card,
          label: input.label,
          args: input.args,
          inputs: input.inputs,
          signal: controller.signal,
          onProgress: (p) => {
            updateJob(input.workspaceId, input.sessionId, {
              phase: 'running',
              stage: p.stage || input.label,
              progress: p.max > 0 ? { value: p.value, max: p.max } : null,
            })
          },
        })

        controller.signal.throwIfAborted()
        updateJob(input.workspaceId, input.sessionId, {
          phase: 'saving',
          stage: 'Saving audio clip…',
          progress: null,
        })

        const value = await input.onDone(execution)
        const finished: SoundLiveJob = {
          ...(state.active.get(key)?.job ?? initial),
          running: false,
          phase: 'done',
          stage: 'Done',
          progress: null,
          finishedAt: Date.now(),
          error: null,
        }
        state.active.delete(key)
        emit(input.workspaceId, input.sessionId, finished)
        return value
      } catch (error) {
        const cancelled = controller.signal.aborted || (error instanceof DOMException && error.name === 'AbortError') || (error instanceof Error && error.name === 'AbortError')
        const message = cancelled ? null : (error instanceof Error ? error.message : String(error))
        const ended: SoundLiveJob = {
          ...(state.active.get(key)?.job ?? initial),
          running: false,
          phase: cancelled ? 'cancelled' : 'error',
          stage: cancelled ? 'Cancelled' : 'Failed',
          progress: null,
          finishedAt: Date.now(),
          error: message,
        }
        state.active.delete(key)
        emit(input.workspaceId, input.sessionId, ended)
        await input.onEnded?.(cancelled ? 'cancelled' : 'error', message).catch(() => {})
        throw error
      } finally {
        input.signal?.removeEventListener('abort', onCallerAbort)
      }
    })

    state.queues.set(key, run)
    void run.finally(() => { if (state.queues.get(key) === run) state.queues.delete(key) }).catch(() => {})
    return run
  }

  return {
    execute,

    live(workspaceId: string, sessionId: string): SoundLiveJob | null {
      return state.active.get(stateKey(workspaceId, sessionId))?.job ?? null
    },

    listWorkspace(workspaceId: string): SoundLiveJob[] {
      const prefix = `${workspaceId}\n`
      const out: SoundLiveJob[] = []
      for (const [key, entry] of state.active.entries()) {
        if (key.startsWith(prefix)) out.push(entry.job)
      }
      return out
    },

    cancel(workspaceId: string, sessionId: string): boolean {
      const entry = state.active.get(stateKey(workspaceId, sessionId))
      if (!entry) return false
      entry.controller.abort()
      return true
    },

    async stopWorkspace(workspaceId: string): Promise<void> {
      const prefix = `${workspaceId}\n`
      const pending: Promise<unknown>[] = []
      for (const [key, entry] of state.active.entries()) {
        if (key.startsWith(prefix)) {
          entry.controller.abort()
          const q = state.queues.get(key)
          if (q) pending.push(q.catch(() => {}))
        }
      }
      await Promise.all(pending)
    },
  }
}

const sharedRunnerState = processSingleton<RunnerState>('sound.runner.state', () => ({
  active: new Map(),
  queues: new Map(),
}))

export const soundRunner = createSoundRunner({}, sharedRunnerState)
