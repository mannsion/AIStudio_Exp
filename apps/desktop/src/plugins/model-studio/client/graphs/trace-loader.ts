import { useQuery } from '@tanstack/react-query'
import type { TraceHeader } from '~/plugins/model-studio/contracts/types'
import { decodeTrace, type Trace } from '~/plugins/model-studio/domain/trace'
import { forgeTraceUrl } from '../api'

/** The trace route answers the bytes by default and the header (the `.json` beside the `.bin`) with `?header=1`. */
const headerUrl = (url: string) => `${url}${url.includes('?') ? '&' : '?'}header=1`

async function fetchOk(url: string): Promise<Response> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`The trace could not be read (${response.status}).`)
  return response
}

/** A render's trace, fetched and decoded once (on the main thread: a trace is capped by `studio.trace.bytesMax`). */
export async function loadTrace(sessionId: string, renderId: string): Promise<Trace> {
  const url = forgeTraceUrl(sessionId, renderId)
  const [header, bytes] = await Promise.all([
    fetchOk(headerUrl(url)).then((response) => response.json() as Promise<TraceHeader>),
    fetchOk(url).then(async (response) => new Uint8Array(await response.arrayBuffer())),
  ])
  return decodeTrace(header, bytes)
}

/** The trace of a render that has one; refetched when the render's trace file changes (`stamp`). */
export function useTrace(sessionId: string, renderId: string | null, stamp: number | null) {
  return useQuery({
    queryKey: ['forge-trace', sessionId, renderId, stamp],
    queryFn: () => loadTrace(sessionId, renderId!),
    enabled: Boolean(renderId) && stamp !== null,
    staleTime: Infinity,
    gcTime: 5 * 60_000,
  })
}
