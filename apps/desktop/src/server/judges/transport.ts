/**
 * The judges' one HTTP path: a decision request posted through Conductor's relay on the judge's provider lane, which attaches the
 * stored key and shows the call in the AI queue. Every wire shape (System One, OpenAI Decisions) goes through here.
 *
 * It never throws for an ordinary failure: a judge that is down must narrow a gate, not crash it.
 */

export type JudgeCall = {
  /** The decision provider's id (`catalog.decisionProviders`): its lane in Conductor. */
  provider: string
  /** The path under the provider's base URL: `systemone` or `decisions`. */
  path: string
  /** JSON, or a finished multipart body (System One with pictures) sent byte for byte under `contentType`. */
  body: unknown
  /** The body's content type when `body` is bytes (`multipart/form-data; boundary=…`); JSON otherwise. */
  contentType?: string
  /** Extra request headers the judge's API documents (System One's `TypeSafe-Danger-Zone-Images`); Conductor forwards them. */
  headers?: Record<string, string>
  /** The short plain words the AI queue shows for this call. */
  label: string
  workspaceId?: string
  signal?: AbortSignal
  timeoutMs: number
}

export type JudgeReply = { ok: true; body: unknown } | { ok: false; error: string }

export async function postJudge(call: JudgeCall): Promise<JudgeReply> {
  const timeout = AbortSignal.timeout(call.timeoutMs)
  const signal = call.signal ? AbortSignal.any([call.signal, timeout]) : timeout
  try {
    const { aiProxy } = await import('../ai-proxy/client')
    const base = await aiProxy.providerBaseUrl(call.provider)
    const raw = call.body instanceof Uint8Array
    const headers: Record<string, string> = {
      ...call.headers,
      'Content-Type': raw ? call.contentType ?? 'application/octet-stream' : 'application/json',
      Authorization: `Bearer ${aiProxy.token()}`,
      'x-aistudio-source-kind': 'judge',
      'x-aistudio-source-label': encodeURIComponent(call.label),
    }
    if (call.workspaceId) headers['x-aistudio-workspace'] = call.workspaceId
    const response = await fetch(`${base}/${call.path}`, { method: 'POST', headers, body: raw ? call.body as Uint8Array<ArrayBuffer> : JSON.stringify(call.body), signal })
    if (!response.ok) {
      const detail = (await response.text().catch(() => '')).slice(0, 300).trim()
      if (response.status === 401 || response.status === 403) return { ok: false, error: `The judge rejected the API key (HTTP ${response.status}).` }
      return { ok: false, error: `The judge answered HTTP ${response.status}${detail ? `: ${detail}` : '.'}` }
    }
    let body: unknown
    try {
      body = await response.json()
    } catch {
      return { ok: false, error: 'The judge did not return JSON.' }
    }
    return { ok: true, body }
  } catch (error) {
    if (call.signal?.aborted) return { ok: false, error: 'The judge call was cancelled.' }
    if (timeout.aborted) return { ok: false, error: `The judge did not answer within ${Math.round(call.timeoutMs / 1000)} seconds.` }
    return { ok: false, error: `The judge could not be reached: ${error instanceof Error ? error.message : String(error)}` }
  }
}
