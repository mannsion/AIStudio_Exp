/**
 * The anatomy worker's live mesh parts (infrastructure/anatomy/anatomy/live.py): a part file is a little-endian uint32 header
 * length H, H bytes of JSON header ({seq, layer, name, vertices, faces, replaces}), n × 3 float32 vertices and m × 3 uint32
 * triangle indices. A part becomes a one-mesh GLB, the format the viewer loads. Pure.
 */

export type LivePart = { seq: number; layer: string; name: string; positions: Float32Array; indices: Uint32Array }

export function decodePart(data: Uint8Array): LivePart {
  if (data.byteLength < 4) throw new Error('A live part is too short.')
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
  const length = view.getUint32(0, true)
  if (4 + length > data.byteLength) throw new Error('A live part\'s header runs past its end.')
  const header = JSON.parse(new TextDecoder().decode(data.subarray(4, 4 + length))) as Record<string, unknown>
  const n = Number(header.vertices), m = Number(header.faces)
  if (!Number.isInteger(n) || !Number.isInteger(m) || n < 0 || m < 0) throw new Error('A live part\'s header has no sizes.')
  const at = 4 + length
  if (at % 4 !== 0 || at + n * 12 + m * 12 > data.byteLength) throw new Error('A live part is shorter than its header says.')
  // copied, so the arrays are aligned whatever the buffer's offset
  const positions = new Float32Array(data.slice(at, at + n * 12).buffer)
  const indices = new Uint32Array(data.slice(at + n * 12, at + n * 12 + m * 12).buffer)
  for (const index of indices) if (index >= n) throw new Error('A live part names a vertex it does not have.')
  return { seq: Number(header.seq) || 0, layer: String(header.layer ?? ''), name: String(header.name ?? ''), positions, indices }
}

const pad4 = (length: number) => (4 - (length % 4)) % 4

/** One mesh, positions and triangles only, as a binary glTF 2.0 file. */
export function meshGlb(name: string, positions: Float32Array, indices: Uint32Array): Uint8Array {
  const count = positions.length / 3
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < positions.length; i++) {
    const axis = i % 3
    if (positions[i] < min[axis]) min[axis] = positions[i]
    if (positions[i] > max[axis]) max[axis] = positions[i]
  }
  if (!count) { min.fill(0); max.fill(0) }
  const positionBytes = positions.byteLength, indexBytes = indices.byteLength
  const json = {
    asset: { version: '2.0', generator: 'AIStudio characters' },
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name }],
    meshes: [{ name, primitives: [{ attributes: { POSITION: 0 }, indices: 1, mode: 4 }] }],
    buffers: [{ byteLength: positionBytes + indexBytes }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positionBytes, target: 34962 },
      { buffer: 0, byteOffset: positionBytes, byteLength: indexBytes, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count, type: 'VEC3', min, max },
      { bufferView: 1, componentType: 5125, count: indices.length, type: 'SCALAR' },
    ],
  }
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json))
  const jsonLength = jsonBytes.byteLength + pad4(jsonBytes.byteLength)
  const binLength = positionBytes + indexBytes
  const total = 12 + 8 + jsonLength + 8 + binLength
  const out = new Uint8Array(total)
  const view = new DataView(out.buffer)
  view.setUint32(0, 0x46546c67, true)
  view.setUint32(4, 2, true)
  view.setUint32(8, total, true)
  view.setUint32(12, jsonLength, true)
  view.setUint32(16, 0x4e4f534a, true)
  out.set(jsonBytes, 20)
  out.fill(0x20, 20 + jsonBytes.byteLength, 20 + jsonLength)
  const bin = 20 + jsonLength
  view.setUint32(bin, binLength, true)
  view.setUint32(bin + 4, 0x004e4942, true)
  out.set(new Uint8Array(positions.buffer, positions.byteOffset, positionBytes), bin + 8)
  out.set(new Uint8Array(indices.buffer, indices.byteOffset, indexBytes), bin + 8 + positionBytes)
  return out
}
