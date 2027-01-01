import type { ServiceConnection } from '../../../../../infrastructure/conductor/contracts/setup'
import type { CpuInventory, SetupService, SetupStatus } from '../../../../../infrastructure/conductor/contracts/setup-status'
import type { RuntimeSetupStage, WeightroomSetupStatus } from '../../../../../infrastructure/conductor/contracts/runtime-setup'
import { mergeSettingsChanges, settingsValuesEqual } from '../settings-engine/changes'
import { localComputeBackend } from '../services/compute'

export const runtimeSteps = ['weightroom', 'services', 'verify'] as const
export type RuntimeStep = typeof runtimeSteps[number]
export type RuntimeDraft = {
  home: string
  connections: Record<string, ServiceConnection>
}
export type RuntimeDraftState = { revision: string; baseline: RuntimeDraft; value: RuntimeDraft; conflict: string | null }
export type CredentialDraft = { value: string; clear: boolean }
export const emptyCredentialDraft = (): CredentialDraft => ({ value: '', clear: false })
export function credentialChange(draft: CredentialDraft): string | null | undefined { return draft.clear ? null : draft.value.trim() || undefined }
export const libraryCredentialLabels = { hf: 'Hugging Face token', civitai: 'Civitai API key' }
export function missingLibraryCredentials(status: WeightroomSetupStatus, drafts: Record<string, CredentialDraft>) {
  return status.requiredCredentials.filter((id) => {
    const draft = drafts[id] ?? emptyCredentialDraft()
    return draft.clear || (!draft.value.trim() && !status.credentials[id])
  })
}

export function runtimeValues(status: SetupStatus): RuntimeDraft {
  return { home: status.weightroom.home ?? status.weightroom.defaultHome, connections: Object.fromEntries(status.services.map((service) => [service.id, structuredClone(service.connection)])) }
}

/** New polling snapshots merge unrelated saved changes without erasing local form edits. */
export function reconcileRuntimeDraft(previous: RuntimeDraftState | null, status: SetupStatus): RuntimeDraftState {
  const incoming = runtimeValues(status)
  if (!previous) return { revision: status.revision, baseline: incoming, value: structuredClone(incoming), conflict: null }
  if (previous.revision === status.revision && settingsValuesEqual(previous.baseline, incoming)) return previous
  try { return { revision: status.revision, baseline: incoming, value: mergeSettingsChanges(incoming, previous.baseline, previous.value), conflict: null } }
  catch (cause) { return { ...previous, conflict: cause instanceof Error ? cause.message : 'Saved setup changed. Reload the saved configuration.' } }
}

/** Only local services keep a compute backend; other modes cannot carry a stale local claim. */
export function runtimeConnections(draft: RuntimeDraft, services: readonly SetupService[]): Record<string, ServiceConnection> {
  const connections = structuredClone(draft.connections)
  for (const [id, value] of Object.entries(connections)) {
    const hardware = services.find((service) => service.id === id)?.hardware ?? null
    value.computeBackend = value.mode === 'local' ? localComputeBackend(hardware, value.computeBackend) : null
  }
  return connections
}

/** Hidden local selections remain in the draft while a remote URL is edited; only serialization clears them. */
export function mergeRuntimeConnectionDraft(previous: ServiceConnection, next: ServiceConnection): ServiceConnection {
  return { ...next, url: next.mode === 'remote' ? next.url : previous.url, device: next.mode === 'local' ? next.device : previous.device, computeBackend: next.mode === 'local' ? next.computeBackend : previous.computeBackend }
}

export function stepAvailable(step: RuntimeStep, stage: RuntimeSetupStage): boolean {
  return stage === 'ready' || runtimeSteps.indexOf(step) <= runtimeSteps.indexOf(stage)
}

/** The two local services that each hold an NVIDIA device (e.g. the image and video engines), or null unless there are exactly two. */
export function gpuSwapPair(connections: Record<string, ServiceConnection>, serviceIds: readonly string[]): [string, string] | null {
  const holders = serviceIds.filter((id) => connections[id]?.mode === 'local' && connections[id]?.device?.kind === 'nvidia')
  return holders.length === 2 ? [holders[0], holders[1]] : null
}

/** The two connections with their devices exchanged; each keeps its own backend and options. */
export function swapGpuDevices(connections: Record<string, ServiceConnection>, [first, second]: [string, string]): Record<string, ServiceConnection> {
  return { ...connections, [first]: { ...connections[first], device: connections[second].device }, [second]: { ...connections[second], device: connections[first].device } }
}

/**
 * The connections with every service that sits on the CPU, can be turned off and cannot run on this CPU (it lacks AVX2 or
 * FMA) turned off, so Save works; null when nothing changes (or the CPU is not read yet).
 */
export function turnOffIncapableCpuServices(connections: Record<string, ServiceConnection>, services: readonly SetupService[], cpu: CpuInventory | null): Record<string, ServiceConnection> | null {
  if (!cpu || cpu.capable) return null
  let changed = false
  const next = Object.fromEntries(Object.entries(connections).map(([id, connection]) => {
    const service = services.find((entry) => entry.id === id)
    if (connection.mode !== 'local' || connection.device?.kind !== 'cpu' || !service?.allowedModes.includes('disabled')) return [id, connection]
    changed = true
    return [id, { ...connection, mode: 'disabled' as const, url: '', device: null, computeBackend: null }]
  }))
  return changed ? next : null
}
