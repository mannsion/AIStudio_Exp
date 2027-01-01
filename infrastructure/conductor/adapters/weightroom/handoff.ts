import { readFile } from 'node:fs/promises'
import { parseWeightroomHandoff, parseWeightroomPolicy, type WeightroomRuntimePolicy } from '../../contracts/weightroom.ts'
import { publishBootstrapFile, readBootstrapSession } from './bootstrap.ts'

export async function probeBootstrap(policy: WeightroomRuntimePolicy) {
  const marker = await readBootstrapSession(policy)
  return { ready: Boolean(marker), session: marker?.session ?? null }
}

/** Receives private bytes from Docker exec stdin, never from its persisted command or environment. */
export async function receiveBootstrap(policy: WeightroomRuntimePolicy, input: ReadableStream<Uint8Array>) {
  const reader = input.getReader()
  const chunks: Uint8Array[] = []; let length = 0
  let bytes: Uint8Array | null = null
  try {
    for (;;) { const item = await reader.read(); if (item.done) break; length += item.value.length; if (length > policy.handoff.maxBytes) throw new Error('The model library credentials exceed the configured startup limit.'); chunks.push(item.value) }
    bytes = new Uint8Array(length)
    let offset = 0; for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length }
    let value
    try { value = parseWeightroomHandoff(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes))) } catch { throw new Error('The model library startup payload is invalid.') }
    const marker = await readBootstrapSession(policy)
    if (!marker || marker.session !== value.session) throw new Error('The model library restarted during startup. Retry the operation.')
    await publishBootstrapFile(`${policy.handoff.directory}/${policy.handoff.file}`, bytes, true)
    value.sources.hf = null; value.sources.civitai = null
    return { accepted: true }
  } finally { bytes?.fill(0); for (const chunk of chunks) chunk.fill(0); await reader.cancel().catch(() => {}); reader.releaseLock() }
}

if (import.meta.main) {
  try {
    const policy = parseWeightroomPolicy(JSON.parse(await readFile('/config/aistudio/weightroom.json', 'utf8')))
    const action = process.argv[2]
    if (action === 'probe') console.log(JSON.stringify(await probeBootstrap(policy)))
    else if (action === 'receive') console.log(JSON.stringify(await receiveBootstrap(policy, Bun.stdin.stream())))
    else throw new Error('Unknown model library startup action.')
  } catch (error) {
    console.log(JSON.stringify({ error: error instanceof Error ? error.message : 'Model library startup failed.' }))
    process.exit(1)
  }
}
