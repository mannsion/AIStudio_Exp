import type { DockerImage } from '../../../../../infrastructure/conductor/contracts/docker-images'
import { basename, dirname, isInside, joinPath, norm } from './paths'
import type { DiskUseStatus } from './types'

/** What the page says of an entry's status and whether it may be removed: nothing running is ever removed. */
export function entryRemoval(status: DiskUseStatus, noun: string): { label: string; blocked: string | null; warning: string | null } {
  if (status === 'in-progress') return { label: 'In progress', blocked: `It is being worked on now. Stop its work first, then measure again.`, warning: null }
  if (status === 'finished') return { label: 'Finished', blocked: null, warning: `This ${noun} is finished and complete. Removing it deletes its whole folder for good.` }
  return { label: 'Not finished', blocked: null, warning: null }
}

/** A plugin entry's folder must be exactly `<prefix><id>`: one safe segment under the plugin's declared storage root. */
export function validEntryFolder(prefix: string, id: string, folder: string): boolean {
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/.test(id)) return false
  const base = prefix.endsWith('/') ? prefix : `${prefix}/`
  return folder === `${base}${id}`
}

/**
 * What each tag of the selected images frees. Docker frees an image's own bytes only when its last tag goes, so the bytes
 * belong to the last selected tag of an image whose every tag is selected; the other tags free nothing.
 */
export function planImageRemoval(images: readonly DockerImage[], refs: readonly string[]): { ref: string; freed: number; kept: string | null }[] {
  const selected = new Set(refs)
  const out = new Map<string, { ref: string; freed: number; kept: string | null }>()
  for (const image of images) {
    const names = image.tags.length ? image.tags : [image.id]
    const mine = names.filter((name) => selected.has(name))
    if (!mine.length) continue
    const all = mine.length === names.length
    const last = mine.at(-1)!
    for (const ref of mine) {
      out.set(ref, {
        ref,
        freed: all && ref === last ? image.uniqueSize : 0,
        kept: all ? null : `Other tags still name this image: ${names.filter((name) => !selected.has(name)).join(', ')}.`,
      })
    }
  }
  return refs.map((ref) => out.get(ref) ?? { ref, freed: 0, kept: 'Not in the measured list.' })
}

/** Images grouped by repository, biggest first; each group lists its tags newest first. */
export type ImageGroup = { repository: string; images: { image: DockerImage; tags: { ref: string; tag: string }[] }[]; total: number; tagCount: number }

export function groupImages(images: readonly DockerImage[]): ImageGroup[] {
  const groups = new Map<string, DockerImage[]>()
  for (const image of images) {
    const repositories = new Set(image.tags.map((tag) => tag.slice(0, tag.lastIndexOf(':') > tag.lastIndexOf('/') ? tag.lastIndexOf(':') : tag.length)))
    for (const repository of repositories.size ? repositories : new Set(['(untagged)'])) groups.set(repository, [...(groups.get(repository) ?? []), image])
  }
  return [...groups].map(([repository, list]) => {
    const unique = [...new Set(list)].sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    const rows = unique.map((image) => ({
      image,
      tags: image.tags.filter((tag) => tag.startsWith(`${repository}:`)).map((ref) => ({ ref, tag: ref.slice(repository.length + 1) })),
    }))
    // the size of a group is what removing all of it frees: the unique bytes of the images it holds
    return { repository, images: rows, total: unique.reduce((sum, image) => sum + image.uniqueSize, 0), tagCount: rows.reduce((sum, row) => sum + row.tags.length, 0) }
  }).sort((a, b) => b.total - a.total || a.repository.localeCompare(b.repository))
}

/** Total bytes a selection frees. */
export const freedTotal = (items: readonly { freed: number }[]) => items.reduce((sum, item) => sum + item.freed, 0)

// ---- Former storage roots ----------------------------------------------------------------------------------------------------

/**
 * Folders that may be a former storage root: the current root's neighbours named `<name>.old-*` (a root set aside by
 * renaming it), and the root a registered workspace's folder says it was made under (`<root>/workspaces/<name>`), with its
 * own `.old-*` neighbours. `parents` are the folders to look in for those neighbours, `names` the base names to match.
 */
export function formerRootSearch(input: { root: string; defaultRoot: string; pendingRoot: string | null; workspaceFolders: readonly string[]; formerRoots?: readonly string[] }): { parents: string[]; names: string[]; direct: string[] } {
  const known = [input.root, input.defaultRoot, ...(input.pendingRoot ? [input.pendingRoot] : [])].map(norm)
  const parents = new Set<string>()
  const names = new Set<string>()
  const direct = new Set<string>()
  for (const root of known) { parents.add(dirname(root)); names.add(basename(root)) }
  // roots recorded by earlier root changes: the folder itself, and its renamed `<name>.old-*` siblings
  for (const former of (input.formerRoots ?? []).map(norm)) {
    parents.add(dirname(former)); names.add(basename(former))
    if (!known.includes(former)) direct.add(former)
  }
  for (const folder of input.workspaceFolders.map(norm)) {
    const holder = dirname(folder)
    if (basename(holder) !== 'workspaces') continue
    const root = dirname(holder)
    if (known.includes(root)) continue
    direct.add(root); parents.add(dirname(root)); names.add(basename(root))
  }
  return { parents: [...parents], names: [...names].filter(Boolean), direct: [...direct] }
}

/**
 * Recorded former roots nothing is left of: neither the folder nor a renamed `<name>.old-*` beside it is on disk now
 * (`present`: the folders found). They are dropped from the pointer, so the list holds only what can still be found.
 */
export function vanishedFormerRoots(formers: readonly string[], present: readonly string[]): string[] {
  const found = present.map(norm)
  return formers.map(norm).filter((former) => !found.some((path) => path === former || (dirname(path) === dirname(former) && basename(path).startsWith(`${basename(former)}.old-`))))
}

/** The folders of `parent`'s listing that are `<name>.old-*` for one of `names`. */
export function oldRootNames(listing: readonly string[], names: readonly string[]): string[] {
  return listing.filter((entry) => names.some((name) => entry.startsWith(`${name}.old-`) && entry.length > name.length + 5))
}

export type FormerRootCheck = { ok: true } | { ok: false; reason: string }

/**
 * Whether a folder may be removed as a former storage root. It must have the storage layout (`global/` and `workspaces/`),
 * must not be, hold or lie inside the current root, and must hold none of the folders any registered workspace or Settings ›
 * Storage uses now (`inUse`).
 */
export function checkFormerRoot(input: { candidate: string; root: string; inUse: readonly string[]; hasGlobal: boolean; hasWorkspaces: boolean; isSymlink?: boolean }): FormerRootCheck {
  const candidate = norm(input.candidate)
  if (!candidate || candidate === '/' || dirname(candidate) === candidate) return { ok: false, reason: 'That is not a storage folder.' }
  if (input.isSymlink) return { ok: false, reason: 'It is a link, not a folder.' }
  if (isInside(input.root, candidate)) return { ok: false, reason: 'It is the current storage root or holds it.' }
  if (isInside(candidate, input.root)) return { ok: false, reason: 'It lies inside the current storage root.' }
  if (!input.hasGlobal || !input.hasWorkspaces) return { ok: false, reason: 'It does not have the storage layout (global/ and workspaces/).' }
  const busy = input.inUse.find((path) => isInside(path, candidate) || isInside(candidate, path))
  if (busy) return { ok: false, reason: `A folder AIStudio uses now is inside it: ${busy}.` }
  return { ok: true }
}

/** Where a plugin entry lives on disk: its folder under the workspace's images or videos folder, else the workspace's. */
export const entryPath = (paths: { folder: string; images: string | null; videos: string | null }, area: 'images' | 'videos', folder: string) =>
  joinPath(paths[area] ?? paths.folder, folder)
