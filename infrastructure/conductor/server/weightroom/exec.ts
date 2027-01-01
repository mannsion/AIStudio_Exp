import type Docker from 'dockerode'
import type { WeightroomRuntimePolicy } from '../../contracts/weightroom.ts'
import { decodeDockerOutput } from '../control/output.ts'

/** Fixed container adapter; sensitive payloads use only stdin and remain outside Docker metadata. */
export async function runWeightroomAdapter(container: Docker.Container, action: 'probe' | 'receive', policy: WeightroomRuntimePolicy, signal: AbortSignal, input?: Uint8Array): Promise<unknown> {
  const timeout = AbortSignal.timeout(policy.handoff.timeoutMs)
  const combined = AbortSignal.any([signal, timeout])
  combined.throwIfAborted()
  if (input && input.length > policy.handoff.maxBytes) throw new Error('The model library credentials exceed the configured startup limit.')
  const execution = await container.exec({ Cmd: ['bun', 'run', '/opt/aistudio/adapters/weightroom/handoff.ts', action], AttachStdin: Boolean(input), AttachStdout: true, AttachStderr: true })
  combined.throwIfAborted()
  const stream = await execution.start({ hijack: true, stdin: Boolean(input) })
  const cancel = () => stream.destroy(new Error('Model library startup cancelled.'))
  combined.addEventListener('abort', cancel, { once: true })
  const chunks: Uint8Array[] = []; let size = 0
  try {
    if (combined.aborted) cancel()
    if (input) stream.end(Buffer.from(input.buffer, input.byteOffset, input.byteLength))
    for await (const chunk of stream) {
      size += chunk.length
      if (size > policy.handoff.responseBytes) { stream.destroy(); throw new Error('The model library startup response exceeds its configured limit.') }
      chunks.push(new Uint8Array(chunk))
    }
    combined.throwIfAborted()
    const bytes = Buffer.concat(chunks)
    let result: { error?: unknown }
    try { result = JSON.parse(decodeDockerOutput(bytes)) } catch { throw new Error('The model library startup adapter returned an invalid response. Recreate the container and retry.') }
    if ((await execution.inspect()).ExitCode !== 0) {
      const allowed = ['The model library restarted during startup. Retry the operation.', 'The model library startup protocol is outdated. Retry to recreate its container.', 'The model library startup marker is invalid.']
      throw new Error(typeof result.error === 'string' && allowed.includes(result.error) ? result.error : 'The model library could not accept its saved configuration. Recreate the container and retry.')
    }
    return result
  } catch (error) {
    if (signal.aborted) throw signal.reason
    if (timeout.aborted && !signal.aborted) throw new Error('The model library startup adapter timed out. Retry startup.')
    throw error
  } finally { combined.removeEventListener('abort', cancel); for (const chunk of chunks) chunk.fill(0); stream.destroy() }
}
