import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '~/lib/events/resources'
import { withTabSession } from '~/lib/session/tab-session'
import type { MergeMask, MergeRender, MergeTraceHeader } from '~/plugins/model-studio/contracts/merge'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'
import type { MergeTraceState } from '~/plugins/model-studio/server/merge/trace'

/**
 * Server functions and queries for the activation traces and regions of Merge Exp renders (server/merge/trace.ts). A trace
 * draws a finished render again with the tracer inside the model; a region is a mask on the render's picture, found by SAM 3
 * from a phrase or drawn by hand. Their progress is on the render (`trace`, `masks`, refetched with the experiment) and in
 * `mergeTraceStateQuery` while they run. The trace's bytes and the masks' pictures are routes, read by the browser itself.
 */
const id = forgeIdSchema
const renderRequest = v.strictObject({ id, render: id })
const service = async () => import('~/plugins/model-studio/server/merge/trace')
const backend = async () => (await import('~/plugins/model-studio/server/merge/service')).mergeBackend
/** A hand-drawn mask travels as base64 text (about 16 MB of PNG at most). */
const base64 = v.pipe(v.string(), v.minLength(1), v.maxLength(22_000_000))

const bytesOf = (text: string): Uint8Array => Uint8Array.from(atob(text), (char) => char.charCodeAt(0))

// ---- Traces and regions -------------------------------------------------------------------

/** Draws a finished render again with the tracer on; it runs after this call returns (the render's `trace` says where it is). */
export const traceMergeRender = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render: string }) => v.parse(renderRequest, value))
  .handler(async ({ data }): Promise<MergeRender> => (await service()).traceRender(await backend(), data))

/** Stops traces and segmentations: one render's, or all of the experiment's when no render is given. */
export const cancelMergeTrace = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render?: string }) => v.parse(v.strictObject({ id, render: v.optional(id) }), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => (await service()).cancelTrace(await backend(), data))

/** SAM 3 looks for the phrase in the render's picture; the region appears on the render when it is found. Returns the id it will have. */
export const segmentMergeRender = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render: string; phrase: string }) =>
    v.parse(v.strictObject({ id, render: id, phrase: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(200)) }), value))
  .handler(async ({ data }): Promise<{ mask: string }> => (await service()).segmentRender(await backend(), data))

/** Keeps a hand-drawn region: a PNG the size of the picture (or any size), white where the region is, as base64. */
export const drawMergeMask = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render: string; png: string; phrase?: string }) =>
    v.parse(v.strictObject({ id, render: id, png: base64, phrase: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(200))) }), value))
  .handler(async ({ data }): Promise<MergeMask> => (await service()).drawMask(await backend(), { id: data.id, render: data.render, png: bytesOf(data.png), phrase: data.phrase }))

export const deleteMergeMask = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render: string; mask: string }) => v.parse(v.strictObject({ id, render: id, mask: id }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => (await service()).deleteMask(await backend(), data))

/** What traces and regions run or went wrong for the experiment (segmentations that failed or found nothing show here). */
export const getMergeTraceState = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(v.strictObject({ id }), value))
  .handler(async ({ data }): Promise<MergeTraceState> => (await service()).traceState(await backend(), data))

// ---- URLs ---------------------------------------------------------------------------------

/** A render's trace bytes as this tab fetches them (`?header=1` for its JSON header). */
export const mergeTraceUrl = (experimentId: string, renderId: string, header = false) =>
  withTabSession(`/api/studio/merge/${encodeURIComponent(experimentId)}/traces/${encodeURIComponent(renderId)}${header ? '?header=1' : ''}`)

/** A region's mask picture (PNG, white = the region). */
export const mergeMaskUrl = (experimentId: string, renderId: string, maskId: string) =>
  withTabSession(`/api/studio/merge/${encodeURIComponent(experimentId)}/masks/${encodeURIComponent(renderId)}/${encodeURIComponent(maskId)}`)

// ---- Queries ------------------------------------------------------------------------------

/** A trace as the page reads it: the header and the maps' bytes (decode with the domain's `decodeTrace`). */
export type MergeTraceData = { header: MergeTraceHeader; bin: Uint8Array }

async function fetchOk(url: string): Promise<Response> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`The trace could not be read (${response.status}).`)
  return response
}

/** Fetches a render's trace once; a trace drawn again replaces its files, which refetches it. `stamp` (the render's `trace.createdAt`) keeps a new trace from reading as the old one. */
export function mergeTraceQuery(experimentId: string, renderId: string, stamp?: number | null) {
  return queryOptions({
    queryKey: ['merge-trace', experimentId, renderId, stamp ?? null],
    queryFn: async (): Promise<MergeTraceData> => {
      const [header, bin] = await Promise.all([
        fetchOk(mergeTraceUrl(experimentId, renderId, true)).then((response) => response.json() as Promise<MergeTraceHeader>),
        fetchOk(mergeTraceUrl(experimentId, renderId)).then(async (response) => new Uint8Array(await response.arrayBuffer())),
      ])
      return { header, bin }
    },
    staleTime: Infinity,
    gcTime: 5 * 60_000,
    meta: { reads: [resources.files('workspace', `studio/merge/${experimentId}/traces/${renderId}.json`)] },
  })
}

/** A render's trace header alone (what a comparison needs of the baseline: its per-module numbers, not its maps). */
export function mergeTraceHeaderQuery(experimentId: string, renderId: string) {
  return queryOptions({
    queryKey: ['merge-trace-header', experimentId, renderId],
    queryFn: async (): Promise<MergeTraceHeader> => (await fetchOk(mergeTraceUrl(experimentId, renderId, true))).json() as Promise<MergeTraceHeader>,
    staleTime: Infinity,
    gcTime: 5 * 60_000,
    meta: { reads: [resources.files('workspace', `studio/merge/${experimentId}/traces/${renderId}.json`)] },
  })
}

/** Segmentation problems and what runs now; follows run events (a finished trace or region writes the render's document, which the experiment query refetches). */
export const mergeTraceStateQuery = (experimentId: string) => queryOptions({
  queryKey: ['merge-trace-state', experimentId],
  queryFn: () => getMergeTraceState({ data: { id: experimentId } }),
  meta: { reads: [resources.files('workspace', `studio/merge/${experimentId}/renders.json`), resources.run('')] },
})
