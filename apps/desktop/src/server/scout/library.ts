import { roleFits } from '~/lib/engines'
import type { ImageModelOption } from '~/lib/image-inference/catalog'
import { catalogOptions } from '~/server/image-inference/catalog'
import type { WeightroomClient } from '~/server/weightroom/client'
import { rolesInFolder, storeRouteOf, type ScoutSet } from './rules'

/**
 * What is installed in the model library for a family set, role by role (src/server/scout/): every file ComfyUI's loaders can read in
 * the role's folder, as `catalogOptions` lists it (one option per link, a converted copy never an option of its own), with its size
 * and the store page it came from. The scout lists installed files with it (`library`, the flags beside a search hit) and Video › Scripts'
 * engine options list the text encoders, VAEs and control patches with it.
 */

/** The two reads the listing needs; the app's client and Weightroom's own both have them. */
export type LibraryClient = Pick<WeightroomClient, 'models' | 'taxonomy'>

export type InstalledModel = ImageModelOption & {
  /** the role it fills on the engine (`model`, `lora`, `text-encoder`, `vae`, `audio-vae`, `control`, `embedding`) */
  role: string
  /** the record's size on disk */
  bytes: number | null
  /** the Weightroom Browse route of the store page it was installed from (`civitai/376130`); null for a file with no store page */
  page: string | null
}

/**
 * The role of a file in a ComfyUI loader folder: the set's role whose folder it is (the audio VAE and the video VAE share `vae`:
 * the name tells them apart). Null for a folder no role reads.
 */
export function roleOfFolder(set: ScoutSet, folder: string | null, name: string): string | null {
  const roles = rolesInFolder(set, folder)
  if (roles.length > 1) return roles.find((role) => /audio/i.test(role) === /audio/i.test(name)) ?? roles[0]
  return roles[0] ?? null
}

/**
 * The installed files of these roles of a set, by role then title. Only what the roles' families take; `allowed` is the workspace's
 * NSFW policy for a model (`modelPolicy().allowed`), so a hidden model is never listed.
 */
export async function installedModels(client: LibraryClient, set: ScoutSet, roleNames: readonly string[], allowed: (model: { nsfw: boolean }) => boolean): Promise<InstalledModel[]> {
  const rules = roleNames.flatMap((name) => set.roles[name]?.folder ? [set.roles[name]] : [])
  if (!rules.length) return []
  const kinds = [...new Set(rules.flatMap((rule) => rule.kinds))]
  const [taxonomy, pages] = await Promise.all([
    client.taxonomy(),
    Promise.all(kinds.map((kind) => client.models({ target: set.target, kind, view: 'comfyui', sort: 'name' }))),
  ])
  const summaries = new Map(pages.flatMap((page) => page.items).map((item) => [item.id, item]))
  const audio = (role: string) => /audio/i.test(role)
  const found = new Map<string, InstalledModel>()
  for (const rule of rules) {
    // a role beside another in the same folder with the other kind of name (the video and the audio VAE)
    const sibling = rules.some((other) => other !== rule && other.folder === rule.folder && audio(other.role) !== audio(rule.role))
    for (const page of pages) {
      for (const option of catalogOptions(page, rule.folder!, taxonomy)) {
        const key = `${option.id}\n${option.name}`
        if (found.has(key) || !roleFits(rule, option.lineage) || !allowed(option)) continue
        // a VAE of no known family is the audio one when its name says so
        if (sibling && !option.lineage.length && audio(rule.role) !== /audio/i.test(option.name)) continue
        const summary = summaries.get(option.id)
        found.set(key, { ...option, role: rule.role, bytes: summary?.size ?? null, page: summary ? storeRouteOf(summary.sourceRef) : null })
      }
    }
  }
  return [...found.values()].sort((a, b) => a.role.localeCompare(b.role) || a.title.localeCompare(b.title))
}
