import type { VisionBox, VisionError, VisionPipeline, VisionResult, VisionStatus } from '../../../../../infrastructure/vision/contracts/api'
import { serviceEndpoint } from '../services/connections'

/**
 * The app's side of the vision service (infrastructure/vision): its status, the pipeline it runs and one picture's analysis,
 * through the gateway (`<gateway>/vision`, no token). Every failure is an Error whose message is a sentence to show.
 */
export type VisionAnalyzeOptions = {
  signal?: AbortSignal
  timeoutMs?: number
  /** Only these analyzers of the pipeline run (the service's `analyzers` query); all but the explicit ones when omitted. */
  analyzers?: string[]
  /** The subject's box (pixels): the pose readers read it instead of the people the person detector finds, `superanimal` instead
   * of its detector's animals, `dino` instead of the whole picture (the `box` query). */
  box?: VisionBox
  /** Test-time augmentations the pose readers and `superanimal` also read under (the service's `tta` query); each person or animal gains `augmentations`. */
  tta?: string[]
}

/** The `/analyze` query for these options ('' when none). */
export function analyzeQuery(options: Pick<VisionAnalyzeOptions, 'analyzers' | 'box' | 'tta'>): string {
  const params: string[] = []
  if (options.analyzers?.length) params.push(`analyzers=${options.analyzers.map(encodeURIComponent).join(',')}`)
  if (options.box) params.push(`box=${[options.box.x, options.box.y, options.box.width, options.box.height].join(',')}`)
  if (options.tta?.length) params.push(`tta=${options.tta.map(encodeURIComponent).join(',')}`)
  return params.length ? `?${params.join('&')}` : ''
}

export type VisionClient = {
  status(): Promise<VisionStatus>
  /** Makes `pipeline` the one the service runs; it prepares it (convert, load, warm up) and answers its status. */
  putPipeline(pipeline: VisionPipeline): Promise<VisionStatus>
  /** The picture's analysis. A busy or not ready service (503) is waited for as long as it asks, within `timeoutMs`. */
  analyze(bytes: Uint8Array, contentType: string, options?: VisionAnalyzeOptions): Promise<VisionResult>
}

/** The default time a request may take when the caller names none. */
const DEFAULT_TIMEOUT_MS = 60_000
/** How long to wait before asking again when a 503 names no `Retry-After`, and the longest single wait. */
const DEFAULT_RETRY_MS = 1_000
const MAX_RETRY_MS = 5_000

/** The service's own sentence from a `VisionError` body, else what the status says. */
async function failure(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null) as Partial<VisionError> | null
  const message = body?.error?.message
  return new Error(typeof message === 'string' && message ? message : `The vision service answered ${response.status}.`)
}

const unreachable = () => new Error('The vision service could not be reached.')

function retryAfterMs(response: Response): number {
  const seconds = Number(response.headers.get('retry-after'))
  return Math.min(MAX_RETRY_MS, Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : DEFAULT_RETRY_MS)
}

/** Waits `ms`, ending early (and throwing) when `signal` aborts. */
function pause(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason)
    const timer = setTimeout(() => { signal?.removeEventListener('abort', stop); resolve() }, ms)
    const stop = () => { clearTimeout(timer); reject(signal!.reason) }
    signal?.addEventListener('abort', stop, { once: true })
  })
}

export function createVisionClient(baseUrl: () => Promise<string> = () => serviceEndpoint('vision'), fetcher: typeof fetch = fetch): VisionClient {
  async function request(path: string, init: RequestInit, signal?: AbortSignal): Promise<Response> {
    const base = await baseUrl()
    try { return await fetcher(`${base}${path}`, { ...init, signal }) }
    catch (error) {
      const reason = signal?.reason
      if (reason instanceof DOMException && reason.name === 'TimeoutError') throw new Error('The vision service did not answer in time.')
      if (signal?.aborted) throw reason ?? error
      throw unreachable()
    }
  }
  const json = async <T>(response: Response): Promise<T> => response.ok ? await response.json() as T : Promise.reject(await failure(response))
  return {
    async status() {
      return json<VisionStatus>(await request('/status', { method: 'GET' }, AbortSignal.timeout(10_000)))
    },
    async putPipeline(pipeline) {
      return json<VisionStatus>(await request('/pipeline', { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify(pipeline) }, AbortSignal.timeout(30_000)))
    },
    async analyze(bytes, contentType, options = {}) {
      const deadline = Date.now() + (options.timeoutMs ?? DEFAULT_TIMEOUT_MS)
      for (;;) {
        options.signal?.throwIfAborted()
        const left = deadline - Date.now()
        if (left <= 0) throw new Error('The vision service did not answer in time.')
        const signal = options.signal ? AbortSignal.any([options.signal, AbortSignal.timeout(left)]) : AbortSignal.timeout(left)
        let response: Response
        const query = analyzeQuery(options)
        try { response = await request(`/analyze${query}`, { method: 'POST', headers: { 'content-type': contentType }, body: bytes as BodyInit }, signal) }
        catch (error) {
          options.signal?.throwIfAborted()
          if (Date.now() >= deadline) throw new Error('The vision service did not answer in time.')
          throw error
        }
        if (response.status !== 503) return json<VisionResult>(response)
        // not ready or its queue is full: ask again when it says, as long as the deadline allows
        const wait = retryAfterMs(response)
        const problem = await failure(response)
        if (Date.now() + wait >= deadline) throw problem
        await pause(wait, options.signal)
      }
    },
  }
}

/** The client of the vision service behind the gateway. */
export const visionClient: VisionClient = createVisionClient()
