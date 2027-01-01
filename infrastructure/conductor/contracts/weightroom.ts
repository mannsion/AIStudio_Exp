export type WeightroomSourceCredentials = { hf: string | null; civitai: string | null }
export type WeightroomHandoff = { version: 1; session: string; sources: WeightroomSourceCredentials }
export type WeightroomRuntimePolicy = {
  version: 1
  handoff: { directory: string; file: string; waiting: string; maxBytes: number; responseBytes: number; timeoutMs: number; pollMs: number }
  health: { retryStatuses: number[]; startupRetryContentTypes: string[]; errors: Record<string, string> }
  token: { path: string; maxBytes: number; archiveBytes: number }
  filesystem: { image: { kind: 'controller' } | { kind: 'image'; reference: string }; timeoutMs: number; maxOutputBytes: number; directoryEntries: number; libraryMarker: string; libraryMarkerBytes: number }
  vendor: { cwd: string; command: string[]; sourceEnvironment: { hf: string; civitai: string }; clearEnvironment: string[] }
}

export function parseWeightroomPolicy(value: unknown): WeightroomRuntimePolicy {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid model library runtime policy.')
  const policy = value as WeightroomRuntimePolicy
  if (policy.version !== 1 || !policy.handoff || !policy.token || !policy.health || !policy.filesystem || !policy.vendor) throw new Error('Incomplete model library runtime policy.')
  if (!Array.isArray(policy.health.startupRetryContentTypes) || policy.health.startupRetryContentTypes.some((value) => typeof value !== 'string' || !/^[a-z0-9!#$&^_.+-]+\/[a-z0-9!#$&^_.+-]+$/.test(value))) throw new Error('Invalid model library startup content types.')
  if (!Array.isArray(policy.health.retryStatuses) || policy.health.retryStatuses.some((status) => !Number.isInteger(status) || status < 400 || status > 599) || !policy.health.errors || typeof policy.health.errors !== 'object' || Array.isArray(policy.health.errors) || Object.values(policy.health.errors).some((message) => typeof message !== 'string' || !message.trim())) throw new Error('Invalid model library readiness policy.')
  for (const value of [policy.handoff.maxBytes, policy.handoff.responseBytes, policy.handoff.timeoutMs, policy.handoff.pollMs, policy.token.maxBytes, policy.token.archiveBytes, policy.filesystem.timeoutMs, policy.filesystem.maxOutputBytes, policy.filesystem.directoryEntries, policy.filesystem.libraryMarkerBytes]) if (!Number.isSafeInteger(value) || value <= 0) throw new Error('Model library runtime bounds must be positive integers.')
  for (const value of [policy.handoff.directory, policy.token.path, policy.vendor.cwd]) if (typeof value !== 'string' || !value.startsWith('/') || value.split('/').includes('..')) throw new Error('Invalid model library container path.')
  for (const value of [policy.handoff.file, policy.handoff.waiting, policy.filesystem.libraryMarker]) if (typeof value !== 'string' || !/^[a-z][a-z0-9.-]*$/.test(value)) throw new Error('Invalid model library handoff filename.')
  if (!Array.isArray(policy.vendor.command) || !policy.vendor.command.length || policy.vendor.command.some((item) => typeof item !== 'string' || !item)) throw new Error('Invalid model library command.')
  if (!policy.filesystem.image || !['controller', 'image'].includes(policy.filesystem.image.kind) || (policy.filesystem.image.kind === 'image' && !policy.filesystem.image.reference)) throw new Error('Model library directory checks require the deployed controller image or an explicit utility image.')
  for (const name of [...Object.values(policy.vendor.sourceEnvironment), ...policy.vendor.clearEnvironment]) if (!/^[A-Z][A-Z0-9_]*$/.test(name)) throw new Error('Invalid model library environment binding.')
  return policy
}

export function parseWeightroomHandoff(value: unknown): WeightroomHandoff {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid model library bootstrap payload.')
  const input = value as Partial<WeightroomHandoff>
  // A payload from a Conductor older than the removal of the model assistant still carries `assistant`: it is ignored.
  const keys = Object.keys(input).sort().join()
  if (input.version !== 1 || !input.sources || (keys !== 'assistant,session,sources,version' && keys !== 'session,sources,version') || Object.keys(input.sources).sort().join() !== 'civitai,hf') throw new Error('Invalid model library bootstrap payload.')
  delete (input as { assistant?: unknown }).assistant
  if (typeof input.session !== 'string' || !/^[0-9a-f-]{36}$/i.test(input.session)) throw new Error('Invalid model library startup session.')
  for (const value of Object.values(input.sources)) if (value !== null && typeof value !== 'string') throw new Error('Invalid model library source credential.')
  return input as WeightroomHandoff
}

export const weightroomSourceCredentialId = (service: string, source: 'hf' | 'civitai') => `services.${service}.${source === 'hf' ? 'hfToken' : 'civitaiToken'}`
