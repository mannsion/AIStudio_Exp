import { extract, pack } from 'tar-stream'

/** A bounded fixed-file Docker archive; no extraction to a host filesystem. */
export async function archiveFile(name: string, bytes: Uint8Array, uid: number, gid: number, maximum: number): Promise<Uint8Array> {
  const stream = pack() as ReturnType<typeof pack> & AsyncIterable<Uint8Array>
  stream.entry({ name, type: 'file', mode: 0o600, uid, gid, size: bytes.byteLength }, bytes)
  stream.finalize()
  return collect(stream as AsyncIterable<Uint8Array>, maximum)
}

async function collect(stream: AsyncIterable<Uint8Array>, maximum: number): Promise<Uint8Array> {
  const chunks: Uint8Array[] = []
  let size = 0
  for await (const chunk of stream) {
    size += chunk.byteLength
    if (size > maximum) throw new Error('The Docker file transfer exceeds its configured bound.')
    chunks.push(chunk)
  }
  const bytes = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength }
  return bytes
}

export async function readArchivedFile(stream: AsyncIterable<Uint8Array>, name: string, maximum: number, archiveMaximum: number): Promise<Uint8Array> {
  const archive = await collect(stream, archiveMaximum)
  const parser = extract() as ReturnType<typeof extract> & { end(bytes: Uint8Array): void; destroy(): void }
  let bytes: Uint8Array | null = null
  let count = 0
  const reading = (async () => {
    for await (const entry of parser) {
      count++
      if (count !== 1 || entry.header.type !== 'file' || entry.header.name !== name || entry.header.size > maximum || entry.header.size < 0) throw new Error('The service returned an unexpected file archive.')
      bytes = await collect(entry as typeof entry & AsyncIterable<Uint8Array>, maximum)
      if (bytes.byteLength !== entry.header.size) throw new Error('The service file archive is truncated.')
    }
  })()
  parser.end(archive)
  try { await reading } finally { parser.destroy(); archive.fill(0) }
  if (bytes === null || count !== 1) throw new Error('The service file archive is missing its expected file.')
  return bytes
}
