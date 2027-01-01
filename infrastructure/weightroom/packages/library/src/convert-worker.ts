/**
 * One converter thread (`convert.ts` keeps a few): a weight's bytes in, the bytes that replace it out, the buffers handed over
 * rather than copied. A weight the recipe converts becomes its ConvRot INT8 rows and scales; an fp8 tensor it does not convert
 * becomes BF16 (`cast`). An fp8 weight is multiplied out by its `scales` first (one, or one per row; none for a plain cast).
 */

import { applyScale, bf16Bytes, floatsOf, quantizeConvrot, type SourceDtype } from '../../formats/mod.ts'

export type ConvertTask = { id: number; bytes: ArrayBuffer; dtype: SourceDtype; cols: number; groupSize: number; scales: ArrayBuffer | null; cast: boolean }
export type ConvertDone = { id: number; parts: ArrayBuffer[] } | { id: number; error: string }

/** This thread's side of the messages (a worker's global scope, typed by hand: the library is checked with the window types). */
const thread = self as unknown as { onmessage: ((event: MessageEvent<ConvertTask>) => void) | null; postMessage(message: ConvertDone, transfer?: Transferable[]): void }

thread.onmessage = (event) => {
  const { id, bytes, dtype, cols, groupSize, scales, cast } = event.data
  try {
    const values = floatsOf(new Uint8Array(bytes), dtype)
    if (scales) applyScale(values, new Float32Array(scales))
    const parts = cast ? [bf16Bytes(values).buffer as ArrayBuffer] : (() => { const { q, scales: rows } = quantizeConvrot(values, cols, groupSize); return [q.buffer as ArrayBuffer, rows.buffer as ArrayBuffer] })()
    thread.postMessage({ id, parts }, parts)
  } catch (error) {
    thread.postMessage({ id, error: error instanceof Error ? error.message : String(error) })
  }
}
