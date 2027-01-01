import { lstat, readdir, rm, statfs } from 'node:fs/promises'
import { pluginManifests } from '~/plugins/registry/manifests'
import { measureTree, type DiskNode } from '../../lib/disk-use/measure'
import { isInside, joinPath, norm } from '../../lib/disk-use/paths'
import { checkFormerRoot, formerRootSearch, oldRootNames, validEntryFolder, vanishedFormerRoots } from '../../lib/disk-use/plan'
import { buildDiskReport, foldersToMeasure, type EntryList, type LabelledRoot, type WorkspaceInput } from '../../lib/disk-use/report'
import type { DiskReport, MeasureStatus, RemovalResult, RemovalTarget } from '../../lib/disk-use/types'
import { processSingleton } from '../process-singleton'
import { createLocations } from '../storage/locations'
import { storage } from '../storage/service'
import { createRealFs } from './fs'
import type { DiskUseProvider } from './provider'

/**
 * Settings › Disk use on the server: one measurement at a time, run on demand in the background (the page polls its status),
 * and the removals. A removal never takes a path from the page: it names a thing (a character, a Docker tag, a former root) and
 * the server finds it again in a fresh listing or measurement, checks it may go, and only then removes it.
 */

type State = { status: MeasureStatus }
const state = processSingleton<State>('disk-use.measure', () => ({ status: { state: 'idle' } }))

/** The host's file access (a container maps host paths under a mount). */
const real = () => createLocations().real
const fsOf = () => createRealFs(real())

const DEPTH = 5

async function providers(): Promise<{ owner: string; provider: DiskUseProvider }[]> {
  const { pluginServerModules } = await import('../plugins/registry')
  return pluginServerModules.flatMap((module) => module.diskUse ? [{ owner: module.id, provider: module.diskUse }] : [])
}

function declaredRoots(): LabelledRoot[] {
  return pluginManifests.flatMap((manifest) => (manifest.storage?.roots ?? []).map((root) => ({ prefix: root.prefix, area: root.area, plugin: manifest.label })))
}

async function exists(path: string, directory = true): Promise<boolean> {
  try { const info = await lstat(real()(path)); return directory ? info.isDirectory() : true } catch { return false }
}

/** Former storage roots on disk now: found fresh each time, each checked against the layout and the folders in use. */
async function findFormerRoots(paths: { root: string; defaultRoot: string; pendingRoot: string | null; workspaces: string; images: string | null; videos: string | null }, workspaces: readonly WorkspaceInput[]): Promise<{ path: string; reason: string }[]> {
  const search = formerRootSearch({ root: paths.root, defaultRoot: paths.defaultRoot, pendingRoot: paths.pendingRoot, workspaceFolders: workspaces.map((workspace) => workspace.paths.folder), formerRoots: createLocations().formerRoots() })
  const candidates = new Map<string, string>()
  for (const parent of search.parents) {
    let listing: string[] = []
    try { listing = await readdir(real()(parent)) } catch { continue }
    for (const name of oldRootNames(listing, search.names)) candidates.set(joinPath(parent, name), `Set aside by renaming a storage root: ${name}`)
  }
  for (const path of search.direct) if (!candidates.has(path)) candidates.set(path, 'A storage root this machine used before')
  const inUse = [paths.workspaces, paths.images, paths.videos, ...workspaces.flatMap((workspace) => [workspace.paths.folder, workspace.paths.images, workspace.paths.videos])].filter((path): path is string => Boolean(path))
  const out: { path: string; reason: string }[] = []
  const present: string[] = []
  for (const [path, reason] of candidates) {
    let isLink = false
    try { isLink = (await lstat(real()(path))).isSymbolicLink() } catch { continue }
    present.push(path)
    const check = checkFormerRoot({ candidate: path, root: paths.root, inUse, hasGlobal: await exists(joinPath(path, 'global')), hasWorkspaces: await exists(joinPath(path, 'workspaces')), isSymlink: isLink })
    if (check.ok) out.push({ path: norm(path), reason })
  }
  // a recorded root with nothing left of it (deleted by hand) leaves the pointer's list
  const locations = createLocations()
  for (const gone of vanishedFormerRoots(locations.formerRoots(), present)) locations.forgetFormerRoot(gone)
  return out
}

async function workspaceInputs(): Promise<WorkspaceInput[]> {
  return (await storage.workspaces.list()).map((entry) => ({ id: entry.id, name: entry.name, state: entry.state, problem: entry.problem, paths: entry.paths }))
}

async function measure(): Promise<DiskReport> {
  const started = Date.now()
  let done = 0
  const running = (counted: number, step: string): MeasureStatus => state.status = { state: 'running', startedAt: started, counted, step }
  const paths = await storage.paths()
  const workspaces = await workspaceInputs()
  const seen = new Set<string>()
  const fs = fsOf()
  const trees: DiskNode[] = []
  const problems: string[] = []
  for (const folder of foldersToMeasure(paths, workspaces)) {
    running(done, `Measuring ${folder}`)
    const tree = await measureTree(fs, folder, { depth: DEPTH, seen, onCount: (count) => { running(done + count, `Measuring ${folder}`) } })
    done += tree.files
    trees.push(tree)
  }
  running(done, 'Asking plugins what they keep')
  const entries: EntryList[] = []
  for (const { owner, provider } of await providers()) {
    const list: EntryList = { prefix: provider.prefix, area: provider.area, noun: provider.noun, byWorkspace: {} }
    for (const workspace of workspaces.filter((item) => item.state === 'ready')) {
      try { list.byWorkspace[workspace.id] = await provider.list(storage.workspaces.store(workspace.id)) }
      catch (error) { problems.push(`${owner} could not list its ${provider.noun}s in ${workspace.name}: ${error instanceof Error ? error.message : 'unknown error'}`) }
    }
    entries.push(list)
  }
  running(done, 'Looking for older storage roots')
  const former: { node: DiskNode; reason: string }[] = []
  for (const candidate of await findFormerRoots(paths, workspaces)) {
    running(done, `Measuring ${candidate.path}`)
    former.push({ node: await measureTree(fs, candidate.path, { depth: 0, seen: new Set() }), reason: candidate.reason })
  }
  let disk: DiskReport['disk'] = null
  try { const info = await statfs(real()(paths.root)); disk = { total: Number(info.blocks) * Number(info.bsize), free: Number(info.bavail) * Number(info.bsize) } } catch { /* not every system says */ }
  return buildDiskReport({ measuredAt: Date.now(), durationMs: Date.now() - started, disk, paths, workspaces, roots: declaredRoots(), entries, trees, former, problems })
}

export const diskUse = {
  status: (): MeasureStatus => state.status,

  /** Starts a measurement unless one is running; returns at once. */
  start(): MeasureStatus {
    if (state.status.state === 'running') return state.status
    state.status = { state: 'running', startedAt: Date.now(), counted: 0, step: 'Starting' }
    void measure().then((report) => { state.status = { state: 'done', report } }, (error) => { state.status = { state: 'failed', error: error instanceof Error ? error.message : 'The measurement failed.' } })
    return state.status
  },

  async remove(target: RemovalTarget): Promise<RemovalResult> {
    try {
      switch (target.kind) {
        case 'docker-image': return await removeImage(target.ref)
        case 'build-cache': {
          const { pruneBuildCache } = await import('../conductor/disk')
          const result = await pruneBuildCache()
          return { ok: true, freed: result.freed, note: `${result.entries} cache entries removed.` }
        }
        case 'character': return await removeEntry(target.workspaceId, target.id)
        case 'former-root': return await removeFormerRoot(target.path)
      }
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : 'The removal failed.' }
    }
  },
}

async function removeImage(ref: string): Promise<RemovalResult> {
  const { dockerDisk, removeDockerImages } = await import('../conductor/disk')
  const disk = await dockerDisk()
  if (disk.error) return { ok: false, error: `Docker could not be read: ${disk.error}` }
  const image = disk.images.find((item) => item.tags.includes(ref) || (!item.tags.length && item.id === ref))
  if (!image) return { ok: false, error: 'That image is no longer in the list. Measure again.' }
  if (image.blocked) return { ok: false, error: image.blocked }
  const result = await removeDockerImages([ref])
  const one = result.results.find((item) => item.ref === ref)
  if (!one?.ok) return { ok: false, error: one?.error ?? 'Docker did not remove it.' }
  return { ok: true, freed: result.freed, note: result.freed === 0 ? 'The tag is gone; another tag still names the image, so no space came back yet.' : null }
}

async function removeEntry(workspaceId: string, id: string): Promise<RemovalResult> {
  const workspace = (await workspaceInputs()).find((item) => item.id === workspaceId)
  if (!workspace || workspace.state !== 'ready') return { ok: false, error: 'That workspace is not available.' }
  const store = storage.workspaces.store(workspace.id)
  for (const { provider } of await providers()) {
    const entry = (await provider.list(store)).find((item) => item.id === id)
    if (!entry) continue
    if (!validEntryFolder(provider.prefix, entry.id, entry.folder)) return { ok: false, error: 'Its folder is not where the plugin keeps its entries.' }
    if (entry.status === 'in-progress') return { ok: false, error: `It is being worked on now. Stop its work first.` }
    const path = joinPath(workspace.paths[provider.area] ?? workspace.paths.folder, entry.folder)
    const base = joinPath(workspace.paths[provider.area] ?? workspace.paths.folder, provider.prefix)
    if (!isInside(path, base) || path === base) return { ok: false, error: 'Its folder is outside the plugin\'s storage root.' }
    const before = (await measureTree(fsOf(), path, { depth: 0, seen: new Set() })).bytes
    await provider.remove(store, entry.id)
    if (await exists(path, false)) return { ok: false, error: 'The plugin removed it, but its folder is still on disk.' }
    return { ok: true, freed: before, note: null }
  }
  return { ok: false, error: 'That entry is no longer listed. Measure again.' }
}

async function removeFormerRoot(path: string): Promise<RemovalResult> {
  const paths = await storage.paths()
  const found = (await findFormerRoots(paths, await workspaceInputs())).find((item) => item.path === norm(path))
  if (!found) return { ok: false, error: 'That folder is not a former storage root (or it is in use). Measure again.' }
  const before = (await measureTree(fsOf(), found.path, { depth: 0, seen: new Set() })).bytes
  // the folder's own entries go, then the folder: a link inside is removed as a link, never followed
  await rm(real()(found.path), { recursive: true })
  createLocations().forgetFormerRoot(found.path)
  return { ok: true, freed: before, note: null }
}
