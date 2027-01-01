/**
 * The Docker images, build cache and volumes the AIStudio stack made, with their disk use, and their
 * removal (`server/control/`, Docker Engine API). The app never talks to Docker itself; it calls:
 *
 *   GET  /control/disk                              → DockerDisk
 *   POST /control/disk/images/remove   DockerImageRemoval → DockerRemovalResult
 *   POST /control/disk/build-cache/prune  {}         → DockerPruneResult
 *
 * Only AIStudio's own images are listed and removable, by repository name: `aistudio-*`, `weightroom` and
 * `topo-*` (the stack's build bases). Untagged images are left out: Docker keeps no stack label on them, so
 * nothing ties one to AIStudio reliably. A tag is removed only when no container (running or stopped) uses its image; removing a tag
 * frees nothing while another tag still names the same image, and the result says so.
 */

export type DockerImage = {
  /** image id (`sha256:…`) */
  id: string
  /** `repo:tag` names of this image; empty for an untagged old build */
  tags: string[]
  createdAt: string
  /** the image's whole size (shared base layers included), bytes */
  size: number
  /** bytes only this image holds: what removing its last tag frees */
  uniqueSize: number
  /** bytes it shares with other images */
  sharedSize: number
  /** containers (any state) made from it, by name */
  containers: { name: string; running: boolean }[]
  /** the stack's service image a running or configured service uses now (`:local` tags and anything a container runs) */
  inUse: boolean
  /** plain words when it cannot be removed (a container uses it); null when it can */
  blocked: string | null
}

export type DockerDisk = {
  measuredAt: string
  /** Docker could not be reached: the reason; everything else empty */
  error: string | null
  images: DockerImage[]
  buildCache: { total: number; reclaimable: number; entries: number }
  /** the stack's named volumes (the compose project's label, else the `aistudio_` name prefix): sizes only, never removed from here */
  volumes: { name: string; size: number; containers: number }[]
}

export type DockerImageRemoval = {
  /** `repo:tag` names, or image ids for untagged images */
  refs: string[]
}

export type DockerRemovalResult = {
  results: { ref: string; ok: boolean; error: string | null; untagged: string[]; deleted: string[] }[]
  /** bytes freed, measured as the image disk use before minus after */
  freed: number
}

export type DockerPruneResult = { freed: number; entries: number }
