export function decodeDockerOutput(bytes: Uint8Array): string {
  const chunks: Uint8Array[] = []
  let offset = 0
  while (offset + 8 <= bytes.length && (bytes[offset] === 1 || bytes[offset] === 2)) {
    const length = new DataView(bytes.buffer, bytes.byteOffset + offset + 4, 4).getUint32(0)
    if (offset + 8 + length > bytes.length) throw new Error('The Docker process output was truncated.')
    if (bytes[offset] === 1) chunks.push(bytes.subarray(offset + 8, offset + 8 + length))
    offset += 8 + length
  }
  if (!offset) return new TextDecoder().decode(bytes)
  if (offset !== bytes.length) throw new Error('The Docker process output was malformed.')
  return chunks.map((chunk) => new TextDecoder().decode(chunk)).join('')
}

