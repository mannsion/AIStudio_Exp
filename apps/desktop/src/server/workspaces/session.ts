import { WORKSPACE_FILE } from '../../lib/workspace'
import { desktopBootstrap } from '../../lib/policies/bootstrap'
import { GLOBAL_STORE_ID, type CreateWorkspaceInput, type WorkspaceEntry, type WorkspacePaths } from '../../lib/storage/types'
import { globalState } from '../global-store/state'
import { processSingleton } from '../process-singleton'
import { createFiles, type FileStore, StorageLockedError } from '../storage/file-store'
import { storage } from '../storage/service'
import {
  cookieValue, deletePassword, forgetPassword, PASSWORD_FILE, passwordMatches, passwordOf, tokenUnlocks, unlockCookie, unlockToken, writePassword,
} from './password'
import {
  attachSession, authorizeScope as authorizeSessionScope, currentSessionId, detachSession, detachSessionsOn,
  getSession, touchSession,
} from './sessions'

/**
 * The open workspace, for the *requesting* tab session (see `./sessions.ts`). Every workspace is a registered
 * folder (`storage.workspaces`); several can be open at once (one per tab session, or several sessions mirroring
 * the same one). Workspace memory (the last opened one) lives in the global store and is a convenience for the
 * session that has no attachment yet (nothing to mirror).
 */
export type ActiveWorkspace = { storeId: string; name: string }

type Session = {
  /** Workspaces this process has open, keyed by workspace id — populated as sessions open/mirror them. */
  open: Map<string, ActiveWorkspace>
  revision: number
  listeners: Set<(revision: number, change: WorkspaceChange) => void>
  events: (() => void) | null
  /** Run before a workspace this call is attached to changes (cancel jobs that write into it). */
  beforeChange: Set<(storeId: string) => Promise<void>>
  testStore?: FileStore | null
}

const session = processSingleton<Session>('workspaces.session', () => ({
  open: new Map(), revision: 0, listeners: new Set(), events: null, beforeChange: new Set(),
}))

/** The requesting tab session id, with a stable fallback for background work and tests (no header). */
function requestSession(): string {
  return currentSessionId() ?? 'background'
}

/** A workspace with a password, opened without it (or without this browser's unlock cookie). */
export class WorkspaceLockedError extends Error {
  constructor(name: string) {
    super(`${name} has a password: enter it to open the workspace.`)
    this.name = 'WorkspaceLockedError'
  }
}

// --- workspace passwords (./password.ts): the unlock cookie a request carries decides ------------------------------------

/** 400 days: the most a browser keeps a cookie; it ends sooner when the workspace is locked, left or switched away from. */
const UNLOCK_COOKIE = { httpOnly: true, sameSite: 'strict' as const, path: '/', maxAge: 400 * 24 * 60 * 60 }

const passwordState = (storeId: string) => passwordOf(storeId, () => storage.workspaces.store(storeId))

/** The unlock token this request carries for a workspace (none outside a request: background work, tests). */
async function requestToken(storeId: string): Promise<string | undefined> {
  try {
    const { getCookie } = await import('@tanstack/react-start/server')
    return getCookie(unlockCookie(storeId))
  } catch {
    return undefined
  }
}

/** Whether this request may use a workspace: it has no password, or the request carries its unlock token (`token`, else its cookie). */
async function unlocked(storeId: string, token?: string): Promise<boolean> {
  const state = await passwordState(storeId)
  if (state.kind === 'none') return true
  if (state.kind === 'damaged') return false
  return await tokenUnlocks(token ?? await requestToken(storeId), storeId, state.record)
}

async function setUnlockCookie(storeId: string, token: string) {
  const { setCookie } = await import('@tanstack/react-start/server')
  setCookie(unlockCookie(storeId), token, UNLOCK_COOKIE)
}

/** This browser forgets its unlock of a workspace that has a password (one without needs no cookie). */
async function clearUnlockCookie(storeId: string | null) {
  if (!storeId || (await passwordState(storeId)).kind === 'none') return
  try {
    const { deleteCookie } = await import('@tanstack/react-start/server')
    deleteCookie(unlockCookie(storeId), { path: '/' })
  } catch { /* outside a request there is no cookie to clear */ }
}

/** Refuses work that changes a workspace (rename, relocate, delete) unless this browser has unlocked it. */
async function requireUnlocked(entry: { id: string; name: string }) {
  if (!await unlocked(entry.id)) throw new WorkspaceLockedError(entry.name)
}

export { authorizeSessionScope as authorizeScope }

export function touchCurrentSession() {
  touchSession(requestSession())
}

/** What changed: the paths written in the global store and the open workspace, or `reset` for everything. */
export type WorkspaceChange = { reset: boolean; global: string[]; workspace: string[] }

/** Revision source; each live event stream coalesces notifications using its captured policy. */
export function notifyWorkspaceChanged(change: WorkspaceChange = { reset: true, global: [], workspace: [] }) {
  session.revision += 1
  for (const listener of [...session.listeners]) {
    try { listener(session.revision, change) } catch { session.listeners.delete(listener) }
  }
}

export function subscribe(listener: (revision: number, change: WorkspaceChange) => void) {
  session.listeners.add(listener)
  followStorage()
  return () => { session.listeners.delete(listener) }
}

export function getRevision() {
  return session.revision
}

/** The requesting tab session's open workspace (null while it is at the picker or has none). */
export function activeWorkspace(): ActiveWorkspace | null {
  const tab = getSession(requestSession())
  if (!tab?.storeId) return null
  return session.open.get(tab.storeId) ?? null
}

/** The requesting tab session's workspace files. Throws when it has none open. */
export function activeFileStore(): FileStore {
  if (session.testStore) return session.testStore
  const active = activeWorkspace()
  if (!active) throw new StorageLockedError('No workspace is open.')
  return storage.workspaces.store(active.storeId)
}

/** Tests only: make a plain FileStore the open workspace for every session (null restores the storage service). */
export function openTestWorkspace(store: FileStore | null) {
  session.testStore = store
}

/** Register work to stop before a workspace this call is attached to changes; returns an unregister function. */
export function beforeWorkspaceChange(stop: (storeId: string) => Promise<void>) {
  session.beforeChange.add(stop)
  return () => { session.beforeChange.delete(stop) }
}

/** One storage change stream per process: file changes refresh the app (global store, or an open workspace). */
function followStorage() {
  if (session.events) return
  session.events = storage.onChange((change) => {
    if (change.store === GLOBAL_STORE_ID) notifyWorkspaceChanged({ reset: false, global: change.paths, workspace: [] })
    else if (session.open.has(change.store)) notifyWorkspaceChanged({ reset: false, global: [], workspace: change.paths })
  })
}

async function remembered(): Promise<string | null> {
  try {
    return (await globalState.read('workspaces', { lastOpened: null as string | null }, desktopBootstrap.state.workspaceMemoryBytes)).lastOpened
  } catch {
    return null
  }
}

async function remember(id: string | null) {
  await globalState.write('workspaces', { lastOpened: id }, desktopBootstrap.state.workspaceMemoryBytes)
}

/**
 * Attach the current tab session to `storeId`. The work running in the workspace it leaves keeps running there: a tab opening,
 * locking or leaving a workspace never waits on another workspace's jobs, turns or renders (stop hooks run only when a workspace
 * itself goes: `release`).
 */
async function change(storeId: string | null) {
  const id = requestSession()
  if (storeId) attachSession(id, storeId)
  else detachSession(id)
  notifyWorkspaceChanged()
  followStorage()
}

/** Stop the work writing into a workspace and send every tab on it back to the picker (it stays registered). */
async function release(id: string, cancelQueue = false) {
  for (const stop of [...session.beforeChange]) await stop(id).catch(() => {})
  if (cancelQueue) await (await import('../conductor/control')).conductorControl.cancelWorkspaceQueue(id).catch(() => {})
  session.open.delete(id)
  detachSessionsOn(id)
  void import('../settings-engine/service').then(({ settingsEngine }) => settingsEngine.invalidate())
  notifyWorkspaceChanged()
}

/** The definition file exists and carries the workspace's id (an added or older folder may lack either). */
async function ensureDefinition(entry: WorkspaceEntry) {
  const { readPolicies } = await import('../policies/store')
  const bytes = (await readPolicies()).storage.workspaceDefinitionBytes
  const store = storage.workspaces.store(entry.id)
  const current = await createFiles(store).readJson(WORKSPACE_FILE, bytes) as { id?: string } | null
  if (current?.id === entry.id) return
  const { updateDefinition } = await import('./definition')
  await updateDefinition(store, entry, (definition) => definition)
}

/** `opened`: the caller already let this request in (a new workspace, the password just given). */
async function activate(entry: WorkspaceEntry, opened = false) {
  if (!opened && !await unlocked(entry.id)) throw new WorkspaceLockedError(entry.name)
  const active: ActiveWorkspace = { storeId: entry.id, name: entry.name }
  if (!session.open.has(entry.id)) await ensureDefinition(entry)
  session.open.set(entry.id, active)
  await change(entry.id)
  // bookkeeping in the global store never holds the open: the tab is attached, so the page can show the workspace now
  void storage.workspaces.markOpened(entry.id).catch(() => {})
  void remember(entry.id).catch(() => {})
  return active
}

/** `locks`: the workspaces that have a password, and whether this browser has unlocked each. */
export type WorkspaceSessionState = { workspaces: WorkspaceEntry[]; active: ActiveWorkspace | null; locks: Record<string, 'locked' | 'unlocked'> }

export async function sessionState(): Promise<WorkspaceSessionState> {
  const workspaces = await storage.workspaces.list()
  let dropped = false
  for (const [id, open] of [...session.open]) {
    const entry = workspaces.find((candidate) => candidate.id === id)
    if (!entry || entry.state !== 'ready') { session.open.delete(id); detachSessionsOn(id); dropped = true }
    else if (entry.name !== open.name) open.name = entry.name
  }
  if (dropped) {
    void import('../settings-engine/service').then(({ settingsEngine }) => settingsEngine.invalidate())
    notifyWorkspaceChanged()
  }
  const locks: WorkspaceSessionState['locks'] = {}
  for (const entry of workspaces) {
    if (entry.state !== 'ready') continue
    const state = await passwordState(entry.id).catch(() => null)
    if (state && state.kind !== 'none') locks[entry.id] = await unlocked(entry.id) ? 'unlocked' : 'locked'
  }
  return { workspaces, active: activeWorkspace(), locks }
}

/** The workspaces other sessions already have open, to offer mirroring instead of a fresh open. */
export function mirrorableWorkspaces(): ActiveWorkspace[] {
  return [...session.open.values()]
}

/**
 * Opens a workspace for a tab that has none: the one it had before (`preferred`, after a restart forgot it) when it is
 * available, otherwise the last opened or the only available one. Runs at most once per tab session.
 */
export async function autoOpen(preferred: string | null = null): Promise<ActiveWorkspace | null> {
  if (activeWorkspace()) return activeWorkspace()
  const tab = getSession(requestSession())
  if (tab?.autoOpened) return null
  if (tab) tab.autoOpened = true
  const ready = (await storage.workspaces.list()).filter((entry) => entry.state === 'ready')
  const previous = preferred ? ready.find((entry) => entry.id === preferred) : undefined
  // a workspace with a password waits in the list until its password is given
  const open = async (entry: WorkspaceEntry) => await unlocked(entry.id) ? await activate(entry, true) : null
  if (previous) return await open(previous)
  const last = await remembered()
  const choice = ready.find((entry) => entry.id === last) ?? (ready.length === 1 ? ready[0] : null)
  return choice ? await open(choice) : null
}

export async function openWorkspace(id: string) {
  const entry = await storage.workspaces.refresh(id)
  if (entry.state !== 'ready') throw new Error(entry.problem ?? 'This workspace is unavailable.')
  const previous = getSession(requestSession())?.storeId ?? null
  const active = await activate(entry)
  if (previous !== id) await clearUnlockCookie(previous)
  return active
}

/**
 * Open a workspace with its password: the right one gives this browser its unlock cookie, then the workspace opens (and the
 * one this tab leaves is locked again). A workspace with no password just opens.
 */
export async function unlockWorkspace(id: string, password: string) {
  const entry = await storage.workspaces.refresh(id)
  if (entry.state !== 'ready') throw new Error(entry.problem ?? 'This workspace is unavailable.')
  forgetPassword(id)
  const state = await passwordState(id)
  if (state.kind === 'damaged') throw new Error(`${entry.name}'s password file (${PASSWORD_FILE} in its folder) cannot be read. Delete that file to remove the password.`)
  if (state.kind === 'set') {
    if (!await passwordMatches(state.record, password)) throw new Error('That is not the password.')
    await setUnlockCookie(id, await unlockToken(id, state.record))
  }
  const previous = getSession(requestSession())?.storeId ?? null
  const active = await activate(entry, true)
  if (previous !== id) await clearUnlockCookie(previous)
  return active
}

/** Lock the open workspace again: this browser's unlock cookie goes and the tab returns to the workspace list. */
export async function lockWorkspace() {
  const active = activeWorkspace()
  if (!active) return
  await clearUnlockCookie(active.storeId)
  await change(null)
}

/** Set (or change) the open workspace's password: its hash goes to the workspace folder and this browser stays unlocked. */
export async function setWorkspacePassword(password: string) {
  const active = activeWorkspace()
  if (!active) throw new StorageLockedError('No workspace is open.')
  const record = await writePassword(storage.workspaces.store(active.storeId), password)
  forgetPassword(active.storeId)
  await setUnlockCookie(active.storeId, await unlockToken(active.storeId, record))
  notifyWorkspaceChanged()
}

/** Remove the open workspace's password (its file goes); anyone can open it again. */
export async function removeWorkspacePassword() {
  const active = activeWorkspace()
  if (!active) throw new StorageLockedError('No workspace is open.')
  await clearUnlockCookie(active.storeId)
  await deletePassword(storage.workspaces.store(active.storeId))
  forgetPassword(active.storeId)
  notifyWorkspaceChanged()
}

/**
 * Every request from a tab on a workspace with a password must carry that workspace's unlock cookie (`cookies`: the request's
 * cookie header). Without it (locked in another tab, the password changed, the file put back by hand) the tab leaves the
 * workspace and the request goes on with none: it gets nothing of the workspace, and the page shows the workspace list.
 */
export async function enforceWorkspaceLock(cookies: string | null): Promise<void> {
  const active = activeWorkspace()
  if (!active || currentSessionId() === null) return
  if (await unlocked(active.storeId, cookieValue(cookies, unlockCookie(active.storeId)) ?? '')) return
  await change(null)
}

/** Create a workspace (with the plugins it leaves out written into its definition) and open it. */
export async function createWorkspace(input: CreateWorkspaceInput) {
  const created = await storage.workspaces.create(input)
  const disabledPlugins = input.disabledPlugins ?? []
  if (disabledPlugins.length) {
    const { updateDefinition } = await import('./definition')
    await updateDefinition(storage.workspaces.store(created.id), created, (definition) => ({ ...definition, name: created.name, disabledPlugins: [...new Set(disabledPlugins)].sort() }))
  }
  return await activate(created)
}

/** Register an existing workspace folder; it is not opened. */
export async function addExistingWorkspace(folder: string) {
  const entry = await storage.workspaces.add(folder)
  notifyWorkspaceChanged()
  return entry
}

/** Probe a workspace again; an open one that turned unavailable closes. */
export async function refreshWorkspace(id: string) {
  const entry = await storage.workspaces.refresh(id)
  if (entry.state !== 'ready' && session.open.has(id)) await release(id)
  else notifyWorkspaceChanged()
  return entry
}

/** Point a workspace at other folders (moves nothing); tabs on it return to the list. */
export async function relocateWorkspace(id: string, paths: Partial<WorkspacePaths>) {
  const current = await storage.workspaces.get(id)
  if (current?.state === 'ready') await requireUnlocked(current)
  await release(id)
  const entry = await storage.workspaces.relocate(id, paths)
  notifyWorkspaceChanged()
  return entry
}

export async function renameWorkspace(id: string, name: string) {
  const current = await storage.workspaces.get(id)
  if (current?.state === 'ready') await requireUnlocked(current)
  const entry = await storage.workspaces.rename(id, name)
  const open = session.open.get(id)
  if (open) {
    open.name = entry.name
    const { updateDefinition } = await import('./definition')
    await updateDefinition(storage.workspaces.store(id), entry, (definition) => ({ ...definition, name: entry.name })).catch(() => {})
  }
  notifyWorkspaceChanged()
  return entry
}

/** Remove from the list; files stay where they are. */
export async function forgetWorkspace(id: string) {
  await release(id)
  await storage.workspaces.forget(id)
  if (await remembered() === id) await remember(null).catch(() => {})
  notifyWorkspaceChanged()
}

/** Mirror another tab session's open workspace: attach without opening anything new. */
export async function mirrorWorkspace(storeId: string) {
  const active = session.open.get(storeId)
  if (!active) throw new StorageLockedError('That workspace is not open in this app.')
  if (!await unlocked(storeId)) throw new WorkspaceLockedError(active.name)
  await change(storeId)
  return active
}

/** Back to the workspace list for this tab (locking it again when it has a password); it stays open for any other session on it. */
export async function closeWorkspace() {
  await clearUnlockCookie(getSession(requestSession())?.storeId ?? null)
  await change(null)
}

const collapse = (value: string) => value.replace(/\s+/g, ' ').trim().toLowerCase()

/**
 * Delete a workspace and everything in it, for good, once its name is typed (spaces collapsed, case ignored): its work
 * stops, every tab on it returns to the workspace list, and storage deletes its folders.
 */
export async function deleteWorkspace(input: { id: string; name: string }) {
  const entry = await storage.workspaces.get(input.id)
  if (!entry) throw new Error('That workspace is not in the list.')
  if (collapse(entry.name) !== collapse(input.name)) throw new Error('The name typed does not match this workspace.')
  if (entry.state === 'ready') await requireUnlocked(entry)
  await release(entry.id, true)
  await storage.workspaces.delete(entry.id)
  if (await remembered() === entry.id) await remember(null).catch(() => {})
  notifyWorkspaceChanged()
  return { deleted: entry.id }
}

/** Shutdown: stop every open workspace's work, then ask Conductor to stop the stack. */
export async function shutdownAIStudio() {
  const { conductorControl } = await import('../conductor/control')
  const ids = [...session.open.keys()]
  for (const id of ids) for (const stop of [...session.beforeChange]) await stop(id).catch(() => {})
  await Promise.all(ids.map((id) => conductorControl.cancelWorkspaceQueue(id).catch(() => {})))
  await conductorControl.shutdown().catch(() => {})
}
