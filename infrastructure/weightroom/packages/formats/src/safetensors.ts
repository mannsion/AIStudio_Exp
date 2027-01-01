/**
 * Safetensors header: an 8-byte little-endian length prefix, then that many bytes of JSON
 * mapping tensor name → `{ dtype, shape, data_offsets }`, plus an optional `__metadata__` object
 * of string → string (kohya's `ss_base_model_version`, `modelspec.architecture`, …). Two small
 * range reads (the 8-byte prefix, then the header itself) — no tensor data is ever read.
 */

import type { RangeReader } from '../../core/src/ports.ts'

/** Real files have headers from a few KB to a few hundred KB; 100 MiB is a sanity ceiling against a corrupt or hostile length prefix. */
const MAX_HEADER_BYTES = 100 * 1024 * 1024

export type SafetensorsHeader = {
  headerSize: number
  metadata: Record<string, string>
  tensors: { name: string; dtype: string; shape: number[] }[]
  /** each tensor's [start, end) byte range, relative to where the data begins (`8 + headerSize`) */
  offsets: Record<string, [number, number]>
}

export async function readSafetensorsHeader(reader: RangeReader, signal?: AbortSignal): Promise<SafetensorsHeader> {
  const lenBytes = await reader.read(0, 8, signal)
  if (lenBytes.length < 8) throw new Error('truncated safetensors file: missing 8-byte header length prefix')

  const view = new DataView(lenBytes.buffer, lenBytes.byteOffset, lenBytes.byteLength)
  const headerSizeBig = view.getBigUint64(0, true)
  if (headerSizeBig <= 0n) throw new Error(`invalid safetensors header size: ${headerSizeBig}`)
  if (headerSizeBig > BigInt(MAX_HEADER_BYTES)) {
    throw new Error(`safetensors header too large: ${headerSizeBig} bytes (max ${MAX_HEADER_BYTES})`)
  }
  const headerSize = Number(headerSizeBig)

  const headerBytes = await reader.read(8, headerSize, signal)
  if (headerBytes.length < headerSize) throw new Error('truncated safetensors file: header shorter than its own length prefix')

  const text = new TextDecoder('utf-8', { fatal: true }).decode(headerBytes)
  let json: unknown
  try {
    json = JSON.parse(text)
  } catch (e) {
    throw new Error(`invalid safetensors header JSON: ${(e as Error).message}`)
  }
  if (json === null || typeof json !== 'object' || Array.isArray(json)) {
    throw new Error('invalid safetensors header: expected a JSON object')
  }

  const metadata: Record<string, string> = {}
  const tensors: { name: string; dtype: string; shape: number[] }[] = []
  const offsets: Record<string, [number, number]> = {}

  for (const [name, raw] of Object.entries(json as Record<string, unknown>)) {
    if (name === '__metadata__') {
      if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
        for (const [k, v] of Object.entries(raw as Record<string, unknown>)) metadata[k] = String(v)
      }
      continue
    }
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue
    const entry = raw as { dtype?: unknown; shape?: unknown; data_offsets?: unknown }
    const dtype = typeof entry.dtype === 'string' ? entry.dtype : 'UNKNOWN'
    const shape = Array.isArray(entry.shape) ? entry.shape.map((n) => Number(n)) : []
    tensors.push({ name, dtype, shape })
    const range = entry.data_offsets
    if (Array.isArray(range) && range.length === 2 && range.every((n) => Number.isSafeInteger(n) && n >= 0) && range[1] >= range[0]) offsets[name] = [range[0], range[1]]
  }

  return { headerSize, metadata, tensors, offsets }
}
