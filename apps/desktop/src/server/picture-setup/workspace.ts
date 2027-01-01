import { engineRegistry } from '~/lib/engines'
import { followLoraStrengths } from '~/lib/image-inference/loras'
import type { PictureSetup, SetupLevel } from '~/lib/picture-setup/types'
import type { WorkspaceSettings } from '~/lib/workspace'
import { readCatalog } from '~/server/catalog/store'
import { settingsEngine } from '../settings-engine/service'
import { activeWorkspace } from '../workspaces/session'

/**
 * The open workspace's picture defaults (workspace/settings `pictures`): `all` for every engine and `engines[engine]` for one
 * engine. They are the workspace levels every place that makes pictures chains above its own (Image › Make lines
 * sessions). Global defaults reach a workspace through inheritance like any workspace setting.
 */

/** The workspace's levels for `engine` (all engines only when null), top first. Empty when no workspace is open. */
export async function workspacePictureLevels(engine: string | null): Promise<SetupLevel[]> {
  if (!activeWorkspace()) return []
  const settings = (await settingsEngine.read('workspace', 'workspace/settings')).value as WorkspaceSettings
  const levels: SetupLevel[] = [{ ref: { kind: 'workspace', id: 'all', label: 'the workspace' }, set: settings.pictures?.all && followLoraStrengths(settings.pictures.all) }]
  if (engine) {
    const short = engineRegistry(await readCatalog()).image.find((item) => item.id === engine)?.short ?? engine
    levels.push({ ref: { kind: 'workspace', id: engine, label: `the workspace (${short})` }, set: settings.pictures?.engines?.[engine] && followLoraStrengths(settings.pictures.engines[engine]!) })
  }
  return levels
}

/**
 * The workspace's levels for every image engine in one settings read (the agents' State lists each engine's preset): `all`
 * first, then each engine's own level under its id. Empty when no workspace is open.
 */
export async function workspacePictureLevelsAll(): Promise<{ all: SetupLevel; engines: Record<string, SetupLevel> }> {
  const all: SetupLevel = { ref: { kind: 'workspace', id: 'all', label: 'the workspace' }, set: null }
  if (!activeWorkspace()) return { all, engines: {} }
  const settings = (await settingsEngine.read('workspace', 'workspace/settings')).value as WorkspaceSettings
  all.set = settings.pictures?.all && followLoraStrengths(settings.pictures.all)
  const engines: Record<string, SetupLevel> = {}
  for (const [id, level] of Object.entries(settings.pictures?.engines ?? {})) engines[id] = { ref: { kind: 'workspace', id, label: `the workspace (${id})` }, set: followLoraStrengths(level) }
  return { all, engines }
}

/**
 * Saves one workspace picture level: `all` for every engine, or an image engine's id. An empty set clears the level (an
 * engine's entry is removed). Validated by the settings engine against the workspace/settings schema.
 */
export async function saveWorkspacePicture(scope: 'all' | string, set: PictureSetup | null): Promise<void> {
  if (scope !== 'all' && !engineRegistry(await readCatalog()).image.some((item) => item.id === scope)) throw new Error('Unknown image engine.')
  // the level saved is what the user set: its strengths stand as they are (a 1 typed stays 1)
  const next: PictureSetup | null = set && Object.keys(set).length ? { ...structuredClone(set), ...set.loras ? { loraStrengthFollows: true } : {} } : null
  await settingsEngine.update('workspace', 'workspace/settings', (value) => {
    const settings = value as WorkspaceSettings
    // every stored level gets the one-time upgrade here, so saving settles them all
    const engines: Record<string, PictureSetup> = Object.fromEntries(Object.entries(settings.pictures?.engines ?? {}).map(([id, level]) => [id, followLoraStrengths(level)]))
    let all: PictureSetup = followLoraStrengths(settings.pictures?.all ?? {})
    if (scope === 'all') all = next ?? {}
    else if (next) engines[scope] = next
    else delete engines[scope]
    return { ...settings, pictures: { all, engines } }
  })
}
