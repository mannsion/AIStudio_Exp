import { enabledPluginIds, parseCatalog } from '../../lib/catalog/schema'
import { settingsEngine } from '../settings-engine/service'

/** app/catalog with the enabled plugins (app/plugins), whose manifests' engines join the engine registry. */
export async function readCatalog() {
  const [catalog, plugins] = await Promise.all([settingsEngine.read('global', 'app/catalog'), settingsEngine.read('global', 'app/plugins')])
  return parseCatalog(catalog.value, enabledPluginIds(plugins.value))
}
