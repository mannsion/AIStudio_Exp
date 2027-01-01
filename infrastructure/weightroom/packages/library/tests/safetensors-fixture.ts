import { writeFile } from 'node:fs/promises'
/** Builds a tiny, real-looking safetensors file (valid header + matching byte length) for tests. */
export async function writeFakeSafetensors(
  path: string,
  tensors: Record<string, { dtype: string; shape: number[] }> = { 'lora_up.weight': { dtype: 'F16', shape: [4, 4] } },
): Promise<void> {
  const header: Record<string, unknown> = { __metadata__: { format: 'pt' } }
  let offset = 0
  const dtypeBytes: Record<string, number> = { F16: 2, F32: 4, BF16: 2, F8_E4M3: 1, F8_E5M2: 1, I8: 1 }
  for (const [name, spec] of Object.entries(tensors)) {
    const count = spec.shape.reduce((a, b) => a * b, 1)
    const bytes = count * (dtypeBytes[spec.dtype] ?? 4)
    header[name] = { dtype: spec.dtype, shape: spec.shape, data_offsets: [offset, offset + bytes] }
    offset += bytes
  }
  const headerJson = new TextEncoder().encode(JSON.stringify(header))
  const lenBuf = new Uint8Array(8)
  new DataView(lenBuf.buffer).setBigUint64(0, BigInt(headerJson.length), true)
  const data = new Uint8Array(offset)
  await writeFile(path, new Uint8Array([...lenBuf, ...headerJson, ...data]))
}

export async function writeFakeGguf(path: string): Promise<void> {
  // Not a full GGUF file — just enough bytes to exist; tests only need inspection to fail gracefully
  // or to be skipped, never to block the import. Real header parsing is formats' responsibility.
  await writeFile(path, new TextEncoder().encode('GGUF-fake-not-a-real-header'))
}
