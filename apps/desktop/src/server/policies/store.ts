import { parsePolicies, type AppPolicies } from '../../lib/policies/schema'
import { settingsEngine } from '../settings-engine/service'
import type { SettingsEngine } from '../../lib/settings-engine/types'

export function createPolicyReader(engine: Pick<SettingsEngine, 'read'>) {
  return async (): Promise<AppPolicies> => parsePolicies((await engine.read('global', 'app/policies')).value)
}

/** Capture once at the request, job or turn boundary and pass the snapshot to synchronous logic. */
// the engine is read at the call: this file sits on an import cycle with it, and a hot reload can evaluate this one first
export const readPolicies = (): Promise<AppPolicies> => createPolicyReader(settingsEngine)()
