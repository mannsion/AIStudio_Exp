import type { DockerDisk, DockerPruneResult, DockerRemovalResult } from '../../../../../infrastructure/conductor/contracts/docker-images'
import { ConductorUnavailableError, createConductorTransport } from './transport'

/** Docker reads and removals on a large image store take a long while; the bootstrap request bound is for quick calls. */
const slowCallMs = 10 * 60_000

const emptyDisk = (error: string): DockerDisk => ({ measuredAt: new Date().toISOString(), error, images: [], buildCache: { total: 0, reclaimable: 0, entries: 0 }, volumes: [] })

/** Docker's disk use and cleanup, through Conductor (the app never talks to Docker). */
export function createConductorDisk(request = createConductorTransport()) {
  return {
    /** Conductor's reading of AIStudio's images, build cache and volumes; when Conductor is down, an empty reading with the reason (never a throw). */
    async dockerDisk(): Promise<DockerDisk> {
      try {
        return await request<DockerDisk>('/control/disk', undefined, slowCallMs)
      } catch (error) {
        if (error instanceof ConductorUnavailableError) return emptyDisk(error.status === 503 ? 'Conductor is not running, so Docker\'s disk use cannot be read. Start the stack and try again.' : error.message)
        throw error
      }
    },
    /** Removes the named AIStudio images (`repo:tag` or id). Refusals come back per image; Conductor being down throws a ConductorUnavailableError with a plain message. */
    removeDockerImages: (refs: string[]) => request<DockerRemovalResult>('/control/disk/images/remove', { refs }, slowCallMs),
    /** Removes build cache nothing uses (never the cache a build is using). */
    pruneBuildCache: () => request<DockerPruneResult>('/control/disk/build-cache/prune', {}, slowCallMs),
  }
}

const disk = createConductorDisk()
export const dockerDisk = disk.dockerDisk
export const removeDockerImages = disk.removeDockerImages
export const pruneBuildCache = disk.pruneBuildCache
