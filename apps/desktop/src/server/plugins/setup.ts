import type { PluginManifest, PluginSetupIssue, PluginSetupStatus } from '~/lib/plugins/contracts'
import { parsePluginSettings } from '~/lib/plugins/config'
import { pluginManifests, getPluginManifest } from '~/plugins/registry/manifests'
import { settingsEngine } from '~/server/settings-engine/service'
import { readSecretFile } from '~/lib/secrets-store'
import { evaluatePluginSetup, type PluginSetupCapture } from './evidence'
import { pluginSetupHref } from '~/lib/plugins/routes'
import { validatePluginManifests } from '~/lib/plugins/registry'

export class PluginSetupRequiredError extends Error {
  readonly status = 428
  constructor(readonly pluginId: string) { super(`Configure this plugin before using it: ${pluginSetupHref(pluginId)}`); this.name = 'PluginSetupRequiredError' }
}

type Dependencies = {
  manifests: readonly PluginManifest[]
  capture(): Promise<PluginSetupCapture>
  runtime(status: PluginSetupStatus): Promise<{ ready: boolean; issues?: PluginSetupIssue[]; models?: NonNullable<PluginSetupStatus['runtime']>['models']; services?: NonNullable<PluginSetupStatus['runtime']>['services'] }>
  install(status: PluginSetupStatus): Promise<void>
}

export function createPluginSetupService(deps: Dependencies) {
  validatePluginManifests(deps.manifests)
  function manifest(id: string) {
    const value = deps.manifests.find((plugin) => plugin.id === id)
    if (!value) throw new Error('That plugin is not installed.')
    return value
  }
  /** What it is missing, and with `runtime` how its services and models run now (kept apart: they never stop it opening). */
  async function fromCapture(id: string, capture: PluginSetupCapture, runtime: boolean): Promise<PluginSetupStatus> {
    const status = await evaluatePluginSetup(manifest(id), capture, deps.manifests)
    if (!status.configured || !runtime) return status
    try {
      const current = await deps.runtime(status)
      return { ...status, ready: current.ready, runtime: { issues: current.issues ?? [], models: current.models ?? [], services: current.services ?? [] } }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Its services cannot be checked right now.'
      return { ...status, ready: false, runtime: { issues: [{ id: 'runtime', label: 'Services', message, action: 'Open runtime setup', href: '/settings/setup' }], models: [], services: [] } }
    }
  }
  async function read(id: string, runtime = true) { return fromCapture(id, await deps.capture(), runtime) }
  return {
    read,
    // The app-wide list reads configuration only. Services and models are checked and prepared (install) on the
    // plugin's settings page; nothing re-verifies them per request.
    async list() {
      const capture = await deps.capture()
      return Promise.all(deps.manifests.map((plugin) => fromCapture(plugin.id, capture, false)))
    },
    async install(id: string) {
      const status = await read(id, false)
      if (!status.configured) throw new PluginSetupRequiredError(id)
      await deps.install(status)
      return read(id)
    },
  }
}

const capture = () => settingsEngine.readGlobalWithFiles(async (documents, files): Promise<PluginSetupCapture> => ({ documents, credentials: (await readSecretFile(files)).secrets }))

export const pluginSetup = createPluginSetupService({
  manifests: pluginManifests, capture,
  async runtime(status) {
    const { readRequirementStatus } = await import('~/server/setup/requirements')
    return readRequirementStatus({ services: status.requiredServices, modelGroups: status.requiredModelGroups })
  },
  async install(status) {
    const { installRequirements } = await import('~/server/setup/requirements')
    await installRequirements({ services: status.requiredServices, modelGroups: status.requiredModelGroups })
  },
})

export async function setPluginEnabled(id: string, enabled: boolean) {
  const plugin = getPluginManifest(id)
  if (!plugin) throw new Error('That plugin is not installed.')
  if (plugin.required && !enabled) throw new Error(`${plugin.label} is required and cannot be disabled.`)
  await settingsEngine.update('global', 'app/plugins', (value) => {
    const settings = parsePluginSettings(value)
    return { entries: { ...settings.entries, [id]: { enabled } } }
  })
  return pluginSetup.read(id)
}
