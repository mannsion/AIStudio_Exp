import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { join } from 'node:path'
import shippedPolicies from '../../defaultSettings/app/policies.json' with { type: 'json' }
import { parsePolicies } from '../../src/lib/policies/schema.ts'
import shippedCatalog from '../../defaultSettings/app/catalog.json' with { type: 'json' }
import { parseCatalog } from '../../src/lib/catalog/schema.ts'
import shippedCreation from '../../defaultSettings/workspace/creation.json' with { type: 'json' }
import { parseCreationSettings } from '../../src/lib/workspace-settings/creation.ts'
import type { WorkspaceConfiguration } from '../../src/server/policies/configuration.ts'
import shippedAppSettings from '../../defaultSettings/app/settings.json' with { type: 'json' }
import shippedWorkspaceSettings from '../../defaultSettings/workspace/settings.json' with { type: 'json' }
import { parseAppSettings } from '../../src/lib/app-settings.ts'
import { parseImageInferenceConfig } from '../../src/lib/image-inference/config.ts'
import shippedConductor from '../../defaultSettings/app/conductor.json' with { type: 'json' }
import { parseConductorPolicy } from '../../../../infrastructure/conductor/contracts/policy.ts'

export const TEST_POLICIES = parsePolicies(shippedPolicies.value)
export const TEST_CATALOG = parseCatalog(shippedCatalog.value)
export const TEST_CREATION_SETTINGS = parseCreationSettings(shippedCreation.value, TEST_CATALOG, TEST_POLICIES)
export const TEST_WORKSPACE_CONFIGURATION: WorkspaceConfiguration = { catalog: TEST_CATALOG, policies: TEST_POLICIES, creation: TEST_CREATION_SETTINGS }
export const testWorkspaceConfiguration = async (): Promise<WorkspaceConfiguration> => structuredClone(TEST_WORKSPACE_CONFIGURATION)
export const TEST_APP_SETTINGS = parseAppSettings(shippedAppSettings.value, TEST_CATALOG, TEST_POLICIES)
export const TEST_IMAGE_INFERENCE = parseImageInferenceConfig(shippedWorkspaceSettings.value.agents['image-scratchpad'].imageInference, TEST_CATALOG, TEST_POLICIES)
export const TEST_CONDUCTOR_POLICY = parseConductorPolicy(shippedConductor.value)
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { createSettingsEngine } from '../../src/server/settings-engine/engine.ts'
import { defaultSettingsDirectory, readDefaultSettings } from '../../src/server/settings-engine/defaults.ts'
import { validateSetting, validateSettingsSet } from '../../src/server/settings-engine/validate.ts'

/** Real settings engine with disposable, isolated stores; never contacts the user's vault. */
export async function withSettingsFixture(run: (fixture: {
  engine: ReturnType<typeof createSettingsEngine>
  global: ReturnType<typeof createDiskFileStore>
  workspace: ReturnType<typeof createDiskFileStore>
  root: string
}) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-settings-'))
  const global = createDiskFileStore(join(root, 'global'))
  const workspace = createDiskFileStore(join(root, 'workspace'))
  const engine = createSettingsEngine({
    global: async () => global,
    workspace: () => workspace,
    defaults: () => readDefaultSettings(defaultSettingsDirectory()),
    validate: validateSetting,
    validateSet: validateSettingsSet,
  })
  try {
    await engine.initialize()
    await run({ engine, global, workspace, root })
  } finally { await rm(root, { recursive: true, force: true }) }
}
