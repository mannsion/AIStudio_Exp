import { request } from 'node:http'
import type { DockerDisk, DockerImage, DockerImageRemoval, DockerPruneResult, DockerRemovalResult } from '../../contracts/docker-images.ts'
import { ControlRequestError } from './service.ts'

/** Docker Engine API version the typed `/system/df?type=` queries need (each answers in a second; the whole `/system/df` takes tens of seconds on a large store). */
const API = '/v1.52'
/** The most images one removal request may name. */
export const maxRemovalRefs = 200
/** AIStudio's own images, by repository name: the stack's services (`aistudio-*`, `weightroom`) and its build bases (`topo-*`). Untagged images carry no stack label, so none is listed. */
const stackRepository = /^(aistudio-[A-Za-z0-9._-]+|weightroom|topo-[A-Za-z0-9._-]+)$/
/** `repo:tag` (no registry host) or an image id, short or whole. */
const referenceFormat = /^(?:(?:sha256:)?[0-9a-f]{12,64}|[a-z0-9][a-z0-9._-]*:[A-Za-z0-9_][A-Za-z0-9._-]{0,127})$/

type ImageRow = { Id: string; RepoTags?: string[] | null; Created: number; Size: number; SharedSize: number; Labels?: Record<string, string> | null }
type ContainerRow = { Names: string[]; ImageID: string; State: string }
type VolumeRow = { Name: string; Labels?: Record<string, string> | null; UsageData?: { Size: number; RefCount: number } | null }
type CacheRow = { Size: number; InUse: boolean; Shared: boolean }

function repository(tag: string): string { return tag.slice(0, tag.lastIndexOf(':')) }
function stackTags(row: ImageRow): string[] { return (row.RepoTags ?? []).filter((tag) => tag !== '<none>:<none>' && stackRepository.test(repository(tag))) }

/** AIStudio images with their containers: the pure core of the listing. */
export function stackImages(rows: ImageRow[], containers: ContainerRow[]): DockerImage[] {
  const result: DockerImage[] = []
  for (const row of rows) {
    const tags = stackTags(row)
    if (!tags.length) continue
    const using = containers.filter((container) => container.ImageID === row.Id).map((container) => ({ name: container.Names[0]?.replace(/^\//, '') ?? 'unnamed', running: container.State === 'running' }))
    const shared = row.SharedSize >= 0 ? Math.min(row.SharedSize, row.Size) : 0
    const running = using.filter((container) => container.running).length
    result.push({
      id: row.Id, tags: (row.RepoTags ?? []).filter((tag) => tag !== '<none>:<none>'), createdAt: new Date(row.Created * 1000).toISOString(), size: row.Size, uniqueSize: row.Size - shared, sharedSize: shared,
      containers: using, inUse: running > 0 || tags.some((tag) => tag.endsWith(':local')),
      blocked: using.length ? `${using.length === 1 ? 'A container' : `${using.length} containers`} still use${using.length === 1 ? 's' : ''} this image (${using.map((container) => container.name).join(', ')}). Remove ${using.length === 1 ? 'it' : 'them'} first.` : null,
    })
  }
  return result
}

/**
 * Docker's disk use for the AIStudio stack and the removal of what it no longer needs, over the Engine API socket.
 * `busy` is the control plane's reservation: nothing is removed while a start or another stack operation runs.
 * Removal and pruning run one at a time.
 */
export function createDiskControl(options: { socket: string; project: string; busy: () => boolean }) {
  let working = false

  function call<T>(method: 'GET' | 'POST' | 'DELETE', path: string): Promise<{ status: number; body: T | null; text: string }> {
    // no timeout: the daemon may take a long while on a large image store
    return new Promise((resolve, reject) => {
      const outgoing = request({ socketPath: options.socket, method, path: `${API}${path}`, headers: { host: 'docker' } }, (response) => {
        const chunks: Uint8Array[] = []
        response.on('data', (chunk: Uint8Array) => chunks.push(chunk))
        response.on('end', () => {
          const text = new TextDecoder().decode(new Uint8Array(chunks.flatMap((chunk) => [...chunk])))
          let body: T | null = null
          try { body = JSON.parse(text) as T } catch { /* not JSON */ }
          resolve({ status: response.statusCode ?? 0, body, text })
        })
        response.on('error', reject)
      })
      outgoing.on('error', reject)
      outgoing.end()
    })
  }
  async function get<T>(path: string): Promise<T> {
    const { status, body, text } = await call<T>('GET', path)
    if (status !== 200 || body === null) throw new Error(`Docker answered ${status}: ${text.slice(0, 200)}`)
    return body
  }
  const images = async () => (await get<{ Images?: ImageRow[] | null }>('/system/df?type=image')).Images ?? []
  const containers = () => get<ContainerRow[]>('/containers/json?all=1')

  async function disk(): Promise<DockerDisk> {
    const measuredAt = new Date().toISOString()
    const empty = { measuredAt, images: [], buildCache: { total: 0, reclaimable: 0, entries: 0 }, volumes: [] }
    try {
      const [rows, running, volumes, cache] = await Promise.all([images(), containers(), get<{ Volumes?: VolumeRow[] | null }>('/system/df?type=volume'), get<{ BuildCache?: CacheRow[] | null }>('/system/df?type=build-cache')])
      const entries = cache.BuildCache ?? []
      return {
        measuredAt, error: null, images: stackImages(rows, running),
        buildCache: { total: entries.reduce((sum, entry) => sum + entry.Size, 0), reclaimable: entries.filter((entry) => !entry.InUse && !entry.Shared).reduce((sum, entry) => sum + entry.Size, 0), entries: entries.length },
        volumes: (volumes.Volumes ?? []).filter((volume) => volume.Labels?.['com.docker.compose.project'] === options.project || volume.Name.startsWith(`${options.project}_`))
          .map((volume) => ({ name: volume.Name, size: Math.max(0, volume.UsageData?.Size ?? 0), containers: Math.max(0, volume.UsageData?.RefCount ?? 0) })),
      }
    } catch (error) {
      return { ...empty, error: `Docker's disk use could not be read: ${error instanceof Error ? error.message : 'unknown error'}` }
    }
  }

  async function exclusively<T>(work: () => Promise<T>): Promise<T> {
    if (options.busy()) throw new ControlRequestError('A stack operation is running. Try again when it has finished.', 409)
    if (working) throw new ControlRequestError('Another disk cleanup is running. Try again when it has finished.', 409)
    working = true
    try { return await work() } finally { working = false }
  }
  /** What the image store's layers take on disk, the one number a removal's freed bytes are measured from. */
  const layers = async () => (await get<{ LayersSize?: number }>('/system/df?type=image')).LayersSize ?? 0

  function remove(input: DockerImageRemoval): Promise<DockerRemovalResult> {
    const refs = input?.refs
    if (!Array.isArray(refs) || !refs.length || refs.length > maxRemovalRefs || new Set(refs).size !== refs.length || refs.some((ref) => typeof ref !== 'string' || !referenceFormat.test(ref))) {
      throw new ControlRequestError(`Name between 1 and ${maxRemovalRefs} different images as repo:tag or image id.`)
    }
    return exclusively(async () => {
      const before = await layers()
      const results: DockerRemovalResult['results'] = []
      for (const ref of refs) {
        // each image is checked against a fresh listing, as an earlier removal may have changed what is left
        let verdict: string | null
        try {
          const [rows, running] = await Promise.all([images(), containers()])
          const listed = stackImages(rows, running)
          const match = listed.find((image) => image.tags.includes(ref)) ?? listed.find((image) => image.id.replace('sha256:', '').startsWith(ref.replace('sha256:', '')))
          verdict = !match ? 'This is not a AIStudio image, or it is already gone.' : match.blocked
        } catch (error) { verdict = `Docker could not be read: ${error instanceof Error ? error.message : 'unknown error'}` }
        if (verdict) { results.push({ ref, ok: false, error: verdict, untagged: [], deleted: [] }); continue }
        try {
          const answer = await call<Record<string, string>[] | { message?: string }>('DELETE', `/images/${encodeURIComponent(ref)}?force=false&noprune=false`)
          if (answer.status !== 200 || !Array.isArray(answer.body)) {
            const message = !Array.isArray(answer.body) && answer.body?.message ? answer.body.message : answer.text.slice(0, 200)
            results.push({ ref, ok: false, error: `Docker refused: ${message}`, untagged: [], deleted: [] })
            continue
          }
          results.push({ ref, ok: true, error: null, untagged: answer.body.flatMap((entry) => entry.Untagged ? [entry.Untagged] : []), deleted: answer.body.flatMap((entry) => entry.Deleted ? [entry.Deleted] : []) })
        } catch (error) {
          results.push({ ref, ok: false, error: `Docker could not be reached: ${error instanceof Error ? error.message : 'unknown error'}`, untagged: [], deleted: [] })
        }
      }
      return { results, freed: Math.max(0, before - await layers().catch(() => before)) }
    })
  }

  function pruneBuildCache(): Promise<DockerPruneResult> {
    return exclusively(async () => {
      // no `all`: only cache nothing builds from
      const answer = await call<{ CachesDeleted?: string[] | null; SpaceReclaimed?: number }>('POST', '/build/prune')
      if (answer.status !== 200 || !answer.body) throw new ControlRequestError(`Docker could not prune the build cache: ${answer.text.slice(0, 200)}`, 502)
      return { freed: answer.body.SpaceReclaimed ?? 0, entries: answer.body.CachesDeleted?.length ?? 0 }
    })
  }

  return { disk, remove, pruneBuildCache }
}
