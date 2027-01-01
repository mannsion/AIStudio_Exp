import type { VisionBox, VisionResult, VisionStatus } from '../../../../../infrastructure/vision/contracts/api'
import type { VisionBoot } from '../../lib/vision/types'
import { processSingleton } from '../process-singleton'
import { publish, subscribe } from '../events/bus'
import { pictureAdapter, pictureAt, updatePicture } from '../pictures'
import { activeWorkspace } from '../workspaces/session'
import { createVision, newVisionQueue, type VisionDeps } from './attach'
import { createVisionBoot, newBootStore, type BootDeps, type BootModels } from './boot'
import { visionClient } from './client'
import { visionEnabled, visionEngine, visionPolicy } from './config'

/**
 * Vision for the rest of the app (the service in infrastructure/vision finds objects, people and body points in a picture):
 * a plugin imports this module and nothing else. `attachVision`/`queueVision` analyse pictures it saved or took in and
 * keep the result in each picture's metadata (src/server/pictures); `readVision` reads it back; `analyzePicture` analyses without storing;
 * `analyzeWith` reads PNG bytes with named analyzers and, optionally, a known subject box and test-time augmentations (no storing); `visionStatus`,
 * `visionBoot` and `retryVisionBoot` serve the boot gate. Types are in src/lib/vision/types.ts.
 */
const GROUP_REQUEST = { services: [], modelGroups: ['vision'] } as const

const models: BootModels = {
  status: async () => (await import('../setup/requirements')).readRequirementStatus(GROUP_REQUEST),
  start: async () => (await import('../setup/requirements')).installRequirements(GROUP_REQUEST),
}

const engine = async () => {
  const active = await visionEngine()
  return active && { id: active.id, pipeline: active.pipeline }
}

const attachDeps: VisionDeps = {
  client: visionClient, policy: visionPolicy, enabled: visionEnabled, engine,
  workspaceId: () => activeWorkspace()?.storeId ?? null,
  announce: (workspaceId, event) => { publish(`workspace:${workspaceId}`, 'vision.attached', event) },
  locate: (path) => pictureAt(path)?.ref ?? null,
  metadata: (store, ref) => pictureAdapter(ref.source)?.metadata(store, ref) ?? Promise.resolve(null),
  update: updatePicture,
  now: Date.now,
}

const bootDeps: BootDeps = {
  client: visionClient, models, policy: visionPolicy, enabled: visionEnabled, engine,
  publish: (boot) => { publish('global', 'vision.boot', boot) },
  now: Date.now,
}

// Queue and boot state live once per process (a hot reload makes new copies of this code, never a second queue or boot).
const vision = createVision(attachDeps, processSingleton('vision.queue', newVisionQueue))
const boot = createVisionBoot(bootDeps, processSingleton('vision.boot', newBootStore))

// When the service connection or the engines change, the boot starts over (it changes nothing when the service already runs the pipeline).
const watch = processSingleton<{ restart: () => void; followed: boolean }>('vision.watch', () => ({ restart: () => {}, followed: false }))
watch.restart = () => { boot.retry() }
function followSettings() {
  if (watch.followed) return
  watch.followed = true
  subscribe('global', undefined, (event) => {
    if (event.topic === 'settings.changed' && event.payload.ids.some((id) => id === 'app/services' || id === 'app/catalog')) watch.restart()
  })
}

export const { attachVision, queueVision, analyzePicture, readVision } = vision

/** One PNG's analysis by the named analyzers (explicit ones included); a `box` stands in for the person detector; `tta` adds each person's `augmentations`. Nothing is stored. */
export function analyzeWith(png: Uint8Array, request: { analyzers: string[]; box?: VisionBox; tta?: string[] }, signal?: AbortSignal): Promise<VisionResult> {
  return visionClient.analyze(png, 'image/png', { analyzers: request.analyzers, box: request.box, tta: request.tta, signal })
}

/** The service's status, or null when it cannot be reached (or vision is off). */
export async function visionStatus(): Promise<VisionStatus | null> {
  try { return await visionClient.status() } catch { return null }
}

/** The boot gate's current state; the first call starts getting vision ready. */
export function visionBoot(): VisionBoot {
  followSettings()
  return boot.current()
}

/** Starts the boot over (after a failure). */
export function retryVisionBoot(): VisionBoot {
  followSettings()
  return boot.retry()
}
