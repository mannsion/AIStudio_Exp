import { ConductorUnavailableError, createConductorTransport } from './transport'

/**
 * Narrow control-plane calls Conductor is expected to expose (worker-owned endpoints landing
 * separately): cancelling one workspace's queued/running jobs on seal, and a full stack shutdown.
 * Both tolerate a 404 (the endpoint not deployed yet) and Conductor being unreachable, since sealing
 * or shutting down locally must never get stuck on a Conductor-side gap.
 */
export function createConductorControl(request = createConductorTransport()) {
  async function tolerant(call: () => Promise<unknown>) {
    try {
      await call()
    } catch (error) {
      if (error instanceof ConductorUnavailableError && (error.status === 404 || error.status >= 500 || error.status === 503)) return
      if (!(error instanceof ConductorUnavailableError)) throw error
    }
  }

  return {
    /** Cancels every queued/running job (image runs, agent turns, model requests) for one workspace. */
    cancelWorkspaceQueue: (storeId: string) => tolerant(() => request(`/workspaces/${encodeURIComponent(storeId)}/seal`, {})),
    /** Stops the AIStudio stack (the shutdown menu action, after every workspace has been sealed). */
    shutdown: () => tolerant(() => request('/control/shutdown', {})),
  }
}

export const conductorControl = createConductorControl()
