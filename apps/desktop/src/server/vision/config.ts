import { activeVisionEngine, engineRegistry, type VisionEngine } from '../../lib/engines'
import type { AppPolicies } from '../../lib/policies/schema'
import { readCatalog } from '../catalog/store'
import { readPolicies } from '../policies/store'
import { readServiceConnections } from '../services/connections'

/** What the vision modules read from the app's settings; tests replace these with fixtures. */
export type VisionPolicy = AppPolicies['vision']

export async function visionPolicy(): Promise<VisionPolicy> {
  return (await readPolicies()).vision
}

/** Whether vision runs on this machine: the `vision` connection of app/services is not disabled (a missing one is off). */
export async function visionEnabled(): Promise<boolean> {
  const connection = (await readServiceConnections()).vision
  return Boolean(connection) && connection.mode !== 'disabled'
}

/** The engine the app runs (the first core vision engine of the catalog), or null when none is declared. */
export async function visionEngine(): Promise<VisionEngine | null> {
  return activeVisionEngine(engineRegistry(await readCatalog()))
}
