import { access, constants, mkdir, readdir, readFile, rm, rmdir, stat } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, normalize, relative, resolve } from 'node:path'
import { uuidv7 } from '~/lib/ids'
import type {
  CreateWorkspaceInput, StoragePaths, StorageRoot, StorageSettings, WorkspaceEntry, WorkspacePaths, WorkspacePathsPreview,
} from '../../lib/storage/types'
import { missingFile, writeAtomicJson } from '../persistence/atomic-json'
import type { FileStore } from './file-store'
import { STORE_META } from './folder-store'

/** The workspace definition file inside a workspace folder. */
export const WORKSPACE_FILE = 'aistudio.workspace.json'
const REGISTRY_FILE = 'registry/workspaces.json'
const REGISTRY_BYTES = 4 * 1024 * 1024
const DEFINITION_BYTES = 4 * 1024 * 1024

type Stored = { id: string; name: string; paths: WorkspacePaths; createdAt: number; lastOpenedAt: number | null }

export type RegistryDeps = {
  /** The global store (`registry/workspaces.json` lives in it). */
  global: () => FileStore
  paths: () => StoragePaths
  settings: () => StorageSettings
  roots: () => readonly StorageRoot[]
  /** The fs path of a host path (the container's host prefix); identity on the host. */
  real?: (hostPath: string) => string
  now?: () => number
  /** Per-folder probe deadline: a hung mount reads as unavailable. */
  probeMs?: number
  newId?: () => string
}

function slugOf(name: string): string {
  return name.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48) || 'workspace'
}

function within(parent: string, child: string): boolean {
  const path = relative(resolve(parent), resolve(child))
  return path === '' || (!path.startsWith('..') && !isAbsolute(path))
}

function absolutePath(value: string): string {
  if (!value.trim() || !isAbsolute(value)) throw new Error(`Not an absolute path: ${value}`)
  return normalize(value).replace(/(.)[\\/]+$/, '$1')
}

/**
 * The workspace registry: `registry/workspaces.json` in the global store, plus the probing that
 * says whether each workspace's folders can be read now. A workspace that cannot be read is `unavailable`, never an error.
 */
export function createWorkspaceRegistry(deps: RegistryDeps) {
  const real = deps.real ?? ((path: string) => path)
  const now = deps.now ?? Date.now
  const probeMs = deps.probeMs ?? 3000
  const newId = deps.newId ?? uuidv7
  let tail: Promise<unknown> = Promise.resolve()

  function serial<T>(operation: () => Promise<T>): Promise<T> {
    const run = tail.catch(() => {}).then(operation)
    tail = run
    return run
  }

  async function load(): Promise<Stored[]> {
    const bytes = await deps.global().read(REGISTRY_FILE, REGISTRY_BYTES)
    if (!bytes) return []
    const json = JSON.parse(new TextDecoder().decode(bytes)) as { workspaces?: Stored[] }
    return Array.isArray(json.workspaces) ? json.workspaces : []
  }
  async function save(workspaces: Stored[]) {
    const bytes = new TextEncoder().encode(`${JSON.stringify({ version: 1, workspaces }, null, 2)}\n`)
    await deps.global().write(REGISTRY_FILE, bytes, 'application/json', REGISTRY_BYTES)
  }
  /** A read-modify-write of the registry, serialized. */
  const mutate = <T>(change: (workspaces: Stored[]) => T | Promise<T>) => serial(async () => {
    const workspaces = await load()
    const result = await change(workspaces)
    await save(workspaces)
    return result
  })

  function deadline<T>(promise: Promise<T>, path: string): Promise<T> {
    let timer: ReturnType<typeof setTimeout>
    const timeout = new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error(`${path} did not answer`)), probeMs) })
    return Promise.race([promise, timeout]).finally(() => clearTimeout(timer))
  }

  async function writableDirectory(path: string): Promise<string | null> {
    try {
      const info = await stat(real(path))
      if (!info.isDirectory()) return `${path} is not a folder`
      await access(real(path), constants.R_OK | constants.W_OK)
      return null
    } catch (error) {
      return missingFile(error) ? `${path} was not found` : `${path} cannot be read and written`
    }
  }
  /** Why a workspace folder cannot be used now, or null. */
  async function probeWorkspaceFolder(path: string): Promise<string | null> {
    try {
      const problem = await deadline(writableDirectory(path), path)
      if (problem) return problem
      await readFile(join(real(path), WORKSPACE_FILE))
      return null
    } catch (error) {
      if (missingFile(error)) return `${join(path, WORKSPACE_FILE)} was not found`
      return `${path} cannot be read (${error instanceof Error ? error.message : 'unknown error'})`
    }
  }
  /** An area folder: a writable directory, or missing with a writable parent (created when the workspace opens). */
  async function probeAreaFolder(path: string): Promise<string | null> {
    try {
      return await deadline((async () => {
        try {
          await stat(real(path))
          return await writableDirectory(path)
        } catch (error) {
          if (!missingFile(error)) return `${path} cannot be read`
          return await writableDirectory(dirname(path)).then((problem) => problem ? `${path} was not found and ${problem}` : null)
        }
      })(), path)
    } catch {
      return `${path} did not answer`
    }
  }

  async function entryOf(stored: Stored): Promise<WorkspaceEntry> {
    const checks = await Promise.all([
      probeWorkspaceFolder(stored.paths.folder),
      stored.paths.images ? probeAreaFolder(stored.paths.images) : null,
      stored.paths.videos ? probeAreaFolder(stored.paths.videos) : null,
    ])
    const problem = checks.find((item) => item) ?? null
    return { ...stored, state: problem ? 'unavailable' : 'ready', problem }
  }

  /** The folders a new workspace gets: an explicit value is used as given (null: inside), a missing one takes the default. */
  async function resolvePaths(name: string, given: Partial<WorkspacePaths> = {}, taken: readonly Stored[]): Promise<WorkspacePaths> {
    const settings = deps.settings()
    const parent = settings.workspaces ?? deps.paths().workspaces
    let folder: string
    if (given.folder) folder = absolutePath(given.folder)
    else {
      const slug = slugOf(name)
      for (let index = 1; ; index++) {
        folder = join(parent, index === 1 ? slug : `${slug}-${index}`)
        const used = taken.some((item) => resolve(item.paths.folder) === resolve(folder))
        if (!used && !await stat(real(folder)).then(() => true, () => false)) break
      }
    }
    const area = (value: string | null | undefined, standard: string | null) =>
      value === undefined ? (standard ? join(absolutePath(standard), basename(folder)) : null) : value === null ? null : absolutePath(value)
    return { folder, images: area(given.images, settings.images), videos: area(given.videos, settings.videos) }
  }

  async function readDefinition(folder: string): Promise<Record<string, unknown> | null> {
    try {
      const json = JSON.parse(await readFile(join(real(folder), WORKSPACE_FILE), 'utf8'))
      return json && typeof json === 'object' && !Array.isArray(json) ? json : null
    } catch (error) {
      if (missingFile(error)) return null
      throw error
    }
  }
  async function writeDefinition(folder: string, value: Record<string, unknown>) {
    await writeAtomicJson(join(real(folder), WORKSPACE_FILE), value, DEFINITION_BYTES)
  }

  async function previewOf(input: CreateWorkspaceInput, taken: readonly Stored[]): Promise<WorkspacePathsPreview> {
    const paths = await resolvePaths(input.name, input.paths, taken)
    const problems: string[] = []
    // Parents inside the storage root are AIStudio's own (`<root>/workspaces`, defaults under the root): make them. A parent
    // elsewhere must already exist, so a workspace never lands on the disk under a drive that is not mounted.
    // A configured default folder (Settings › Storage) is made when only it is missing: its own parent must exist.
    const root = deps.paths().root
    const settings = deps.settings()
    for (const parent of [dirname(paths.folder), paths.images && dirname(paths.images), paths.videos && dirname(paths.videos)]) {
      if (!parent) continue
      if (within(root, parent)) await mkdir(real(parent), { recursive: true }).catch(() => {})
      else if ([settings.workspaces, settings.images, settings.videos].some((folder) => folder && resolve(folder) === resolve(parent)) && !await writableDirectory(dirname(parent))) {
        await mkdir(real(parent)).catch(() => {})
      }
    }
    try {
      const entries = await deadline(readdir(real(paths.folder)), paths.folder)
      if (entries.includes(WORKSPACE_FILE)) problems.push(`${paths.folder} already holds a workspace: use Add existing folder`)
      else if (entries.length) problems.push(`${paths.folder} is not empty`)
      else if (await writableDirectory(paths.folder)) problems.push(`${paths.folder} cannot be written`)
    } catch (error) {
      if (!missingFile(error)) problems.push(`${paths.folder} cannot be read`)
      else {
        const parent = await deadline(writableDirectory(dirname(paths.folder)), paths.folder).catch(() => `${paths.folder} did not answer`)
        if (parent) problems.push(`${paths.folder} cannot be created: ${parent}`)
      }
    }
    for (const area of [paths.images, paths.videos]) {
      if (!area) continue
      const problem = await probeAreaFolder(area)
      if (problem) problems.push(problem)
    }
    if (taken.some((item) => resolve(item.paths.folder) === resolve(paths.folder))) problems.push(`${paths.folder} is already a workspace in the list`)
    return { paths, problems }
  }

  async function mustFind(id: string) {
    const stored = (await load()).find((item) => item.id === id)
    if (!stored) throw new Error('Workspace not found.')
    return stored
  }

  async function forget(id: string): Promise<void> {
    await mutate((workspaces) => {
      const index = workspaces.findIndex((item) => item.id === id)
      if (index >= 0) workspaces.splice(index, 1)
    })
  }

  return {
    async list(): Promise<WorkspaceEntry[]> {
      return Promise.all((await serial(load)).map(entryOf))
    },
    async get(id: string): Promise<WorkspaceEntry | null> {
      const stored = (await serial(load)).find((item) => item.id === id)
      return stored ? entryOf(stored) : null
    },
    async refresh(id: string): Promise<WorkspaceEntry> {
      return entryOf(await mustFind(id))
    },
    async preview(input: CreateWorkspaceInput): Promise<WorkspacePathsPreview> {
      return previewOf(input, await serial(load))
    },
    async create(input: CreateWorkspaceInput): Promise<WorkspaceEntry> {
      const name = input.name.trim()
      if (!name) throw new Error('A workspace needs a name.')
      const stored = await mutate(async (workspaces) => {
        const { paths, problems } = await previewOf({ ...input, name }, workspaces)
        if (problems.length) throw new Error(problems.join('; '))
        const id = newId()
        await mkdir(real(paths.folder), { recursive: true })
        for (const area of [paths.images, paths.videos]) if (area) await mkdir(real(area), { recursive: true })
        await writeDefinition(paths.folder, {
          version: 1, id, name, settings: {}, folders: [], ...(input.disabledPlugins?.length ? { disabledPlugins: input.disabledPlugins } : {}),
        })
        const created: Stored = { id, name, paths, createdAt: now(), lastOpenedAt: null }
        workspaces.push(created)
        return created
      })
      return entryOf(stored)
    },
    /** Register an existing folder; its areas are inside it (use relocate to map them). */
    async add(folder: string): Promise<WorkspaceEntry> {
      const path = absolutePath(folder)
      const stored = await mutate(async (workspaces) => {
        const definition = await readDefinition(path)
        if (!definition) throw new Error(`${join(path, WORKSPACE_FILE)} was not found: this is not a workspace folder.`)
        let id = typeof definition.id === 'string' && definition.id ? definition.id : ''
        if (!id) {
          id = newId()
          await writeDefinition(path, { ...definition, id })
        }
        const same = workspaces.find((item) => item.id === id)
        if (same) {
          if (resolve(same.paths.folder) === resolve(path)) return same
          throw new Error(`This workspace is already in the list at ${same.paths.folder}. Relocate it instead.`)
        }
        const added: Stored = {
          id, name: typeof definition.name === 'string' && definition.name ? definition.name : basename(path),
          paths: { folder: path, images: null, videos: null }, createdAt: now(), lastOpenedAt: null,
        }
        workspaces.push(added)
        return added
      })
      return entryOf(stored)
    },
    /** Point a workspace at other folders; nothing moves. */
    async relocate(id: string, paths: Partial<WorkspacePaths>): Promise<WorkspaceEntry> {
      const stored = await mutate(async (workspaces) => {
        const found = workspaces.find((item) => item.id === id)
        if (!found) throw new Error('Workspace not found.')
        found.paths = {
          folder: paths.folder ? absolutePath(paths.folder) : found.paths.folder,
          images: paths.images === undefined ? found.paths.images : paths.images === null ? null : absolutePath(paths.images),
          videos: paths.videos === undefined ? found.paths.videos : paths.videos === null ? null : absolutePath(paths.videos),
        }
        return found
      })
      return entryOf(stored)
    },
    async rename(id: string, name: string): Promise<WorkspaceEntry> {
      const next = name.trim()
      if (!next) throw new Error('A workspace needs a name.')
      const stored = await mutate(async (workspaces) => {
        const found = workspaces.find((item) => item.id === id)
        if (!found) throw new Error('Workspace not found.')
        found.name = next
        return found
      })
      const entry = await entryOf(stored)
      if (entry.state === 'ready') {
        const definition = await readDefinition(stored.paths.folder)
        if (definition) await writeDefinition(stored.paths.folder, { ...definition, name: next })
      }
      return entry
    },
    async markOpened(id: string): Promise<void> {
      await mutate((workspaces) => {
        const found = workspaces.find((item) => item.id === id)
        if (found) found.lastOpenedAt = now()
      })
    },
    /** Remove from the list; files stay. */
    forget,
    /**
     * Delete the workspace folder and, in each of its own area folders, only the plugins' roots of that area and the area
     * store's bookkeeping, then the area folder when empty. Never a shared default parent. Only while ready.
     */
    async delete(id: string): Promise<void> {
      const entry = await entryOf(await mustFind(id))
      if (entry.state !== 'ready') throw new Error(`This workspace is unavailable (${entry.problem}); remove it from the list instead.`)
      const { folder, images, videos } = entry.paths
      const paths = deps.paths()
      const shared = [paths.root, paths.global, paths.workspaces, paths.images, paths.videos, deps.settings().workspaces, deps.settings().images, deps.settings().videos]
        .filter((item): item is string => !!item)
      if (dirname(resolve(folder)) === resolve(folder) || shared.some((item) => within(folder, item))) {
        throw new Error('Refusing to delete a folder that holds the storage root or a shared default folder.')
      }
      for (const [area, path] of [['images', images], ['videos', videos]] as const) {
        if (!path || resolve(path) === resolve(folder) || shared.some((item) => resolve(path) === resolve(item))) continue
        for (const root of deps.roots().filter((item) => item.area === area)) {
          const prefix = root.prefix.replace(/\/+$/, '')
          if (!prefix || prefix.split('/').some((part) => part === '..' || part === '.')) continue
          await rm(join(real(path), ...prefix.split('/')), { recursive: true, force: true })
        }
        // the area store's own bookkeeping (revision, journal) goes with its roots, so an emptied area folder is empty
        await rm(join(real(path), STORE_META), { recursive: true, force: true })
        try {
          if (!(await readdir(real(path))).length) await rmdir(real(path))
        } catch (error) { if (!missingFile(error)) throw error }
      }
      await rm(real(folder), { recursive: true, force: true })
      await forget(id)
    },
  }
}

export type WorkspaceRegistry = ReturnType<typeof createWorkspaceRegistry>
