export type HealthCondition = { path: readonly string[]; equals: string | number | boolean | null }
export type HealthMatch = { statuses: readonly number[]; conditions: readonly HealthCondition[] }
export type HttpHealthStrategy = {
  path: string
  kind: 'text' | 'ok' | 'status' | 'array' | 'conditions'
  field: string | null
  readyConditions: readonly HealthCondition[]
  loading: readonly HealthMatch[]
  unavailable: readonly HealthMatch[]
  errors: readonly HealthMatch[]
}
export type DockerHealthStrategy = { kind: 'docker' }
export type ReadinessResult = { state: 'ready' | 'loading' | 'unhealthy' | 'unavailable'; detail: string; httpStatus?: number }
export type HttpReadinessOptions = {
  /** Complete URL, including the declared health path. */
  url: string
  strategy: HttpHealthStrategy
  timeoutMs: number
  maxBytes: number
  signal?: AbortSignal
  headers?: HeadersInit
  fetch?: typeof fetch
}

/** Health endpoints are small protocol messages; cancel oversized streams before allocating them. */
async function readProbeText(response: Response, maxBytes: number): Promise<string> {
  if (!response.body) return ''
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let size = 0
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      size += value.byteLength
      if (size > maxBytes) { await reader.cancel(); throw new Error('Service readiness response exceeds its configured bound.') }
      chunks.push(value)
    }
  } finally { reader.releaseLock() }
  const bytes = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength }
  return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
}

/** Shared bounded HTTP readiness protocol for the app and Conductor; no infrastructure runtime dependencies. */
export async function probeHttpReadiness(options: HttpReadinessOptions): Promise<ReadinessResult> {
  const { strategy } = options
  let response: Response | null = null
  try {
    options.signal?.throwIfAborted()
    const signal = AbortSignal.any([...(options.signal ? [options.signal] : []), AbortSignal.timeout(options.timeoutMs)])
    response = await (options.fetch ?? fetch)(options.url, { signal, redirect: 'error', headers: options.headers })
    const text = await readProbeText(response, options.maxBytes)
    signal.throwIfAborted()
    let body: unknown = null
    try { body = JSON.parse(text) } catch { /* text readiness protocols do not require JSON */ }
    const conditions = (items: readonly HealthCondition[]) => items.every((condition) => {
      let value: unknown = body
      for (const key of condition.path) value = value && typeof value === 'object' && Object.hasOwn(value, key) ? (value as Record<string, unknown>)[key] : undefined
      return value === condition.equals
    })
    const matches = (items: readonly HealthMatch[]) => items.some((item) => item.statuses.includes(response!.status) && conditions(item.conditions))
    if (matches(strategy.loading)) return { state: 'loading', detail: 'The API reports that its model is loading.', httpStatus: response.status }
    if (matches(strategy.unavailable)) return { state: 'unavailable', detail: 'The service has not reported readiness yet.', httpStatus: response.status }
    if (matches(strategy.errors) || !response.ok) return { state: 'unhealthy', detail: `The service readiness endpoint returned HTTP ${response.status}. Check its configuration and credentials.`, httpStatus: response.status }
    const value = body && typeof body === 'object' && !Array.isArray(body) && strategy.field ? (body as Record<string, unknown>)[strategy.field] : undefined
    const ready = (strategy.kind === 'conditions' ? true : strategy.kind === 'text' ? text.trim() === 'OK' : strategy.kind === 'ok' ? value === true : strategy.kind === 'status' ? value === 'ok' : Array.isArray(value) && value.length > 0) && conditions(strategy.readyConditions)
    return ready ? { state: 'ready', detail: 'Ready.', httpStatus: response.status } : { state: 'unavailable', detail: 'The service answered but has not declared readiness.', httpStatus: response.status }
  } catch (error) {
    const interrupted = error instanceof Error && ['AbortError', 'TimeoutError'].includes(error.name)
    return response && !interrupted ? { state: 'unhealthy', detail: 'The service returned an invalid or oversized readiness response.', httpStatus: response.status } : { state: 'unavailable', detail: 'The service readiness endpoint is not responding.', ...(response ? { httpStatus: response.status } : {}) }
  }
}
