export type CapabilityToken<T> = { readonly id: string; readonly version: number; readonly __type?: T }

/** Shared capability contracts live outside implementations; values are provided by installed plugins. */
export function createCapability<T>(id: string, version = 1): CapabilityToken<T> {
  if (!/^[a-z][a-z0-9.-]*$/.test(id) || !Number.isSafeInteger(version) || version < 1) throw new Error('Invalid plugin capability contract.')
  return Object.freeze({ id, version })
}

export class PluginCapabilityUnavailableError extends Error {
  constructor(readonly capabilityId: string, readonly owner: string | null = null) {
    super(`The ${capabilityId} capability is unavailable${owner ? ` until ${owner} is configured` : ''}.`)
    this.name = 'PluginCapabilityUnavailableError'
  }
}
