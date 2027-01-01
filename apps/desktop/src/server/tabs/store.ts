import * as v from 'valibot'
import { type CenterTab, createCenterTabsSchema, tabsFile } from '../../lib/tabs/types'
import type { AppPolicies } from '../../lib/policies/schema'
import { readPolicies } from '../policies/store'
import { createFiles, type FileStore } from '../storage/file-store'
import { storage } from '../storage/service'
import { activeFileStore } from '../workspaces/session'
import { currentSessionId, getSession, onSessionExpired, sessionsOn } from '../workspaces/sessions'

/**
 * Each tab session's center tabs belong to the workspace (inside its folder, never in
 * project space): `ui/sessions/<sessionId>/tabs.json`. A session mirroring an already-open workspace
 * has no file yet, so its first read copies a sibling session's current tabs (the copy is not
 * written until the next save, so an unread mirror leaves nothing behind). A session's file is
 * removed when it is cleaned up for being idle past the grace period (see `./sessions.ts`); the
 * workspace and every other session on it are untouched.
 */
export function createWorkspaceTabsStore(
  source: FileStore | (() => FileStore),
  policies: () => Promise<AppPolicies> = readPolicies,
  sessionId: () => string = () => currentSessionId() ?? 'background',
) {
  const files = () => createFiles(typeof source === 'function' ? source() : source)

  async function readPath(store: ReturnType<typeof files>, current: AppPolicies, path: string): Promise<CenterTab[] | null> {
    const stored = await store.readJson(path, current.storage.tabsBytes) as { $schema?: string; version?: number; value?: unknown } | null
    if (!stored) return null
    if (stored.$schema !== 'aistudio.workspace-tabs/v1' || stored.version !== 1) throw new Error('Unsupported workspace tab state.')
    const parsed = v.safeParse(createCenterTabsSchema(current), stored.value)
    return parsed.success ? parsed.output : []
  }

  return {
    async read(): Promise<CenterTab[]> {
      const store = files()
      const current = await policies()
      const id = sessionId()
      const own = await readPath(store, current, tabsFile(id))
      if (own) return own
      // A fresh mirror: start from any sibling session already attached to this workspace.
      const storeId = getSession(id)?.storeId
      if (storeId) {
        for (const sibling of sessionsOn(storeId)) {
          if (sibling.id === id) continue
          const theirs = await readPath(store, current, tabsFile(sibling.id))
          if (theirs) return theirs
        }
      }
      return []
    },
    /** Tab lists change on every navigation; they don't count as a workspace change. */
    async write(tabs: CenterTab[]): Promise<void> {
      const store = files()
      const current = await policies()
      await store.serial(() => store.writeJson(tabsFile(sessionId()), { $schema: 'aistudio.workspace-tabs/v1', version: 1, value: v.parse(createCenterTabsSchema(current), tabs) }, current.storage.tabsBytes))
    },
  }
}

export const workspaceTabsStore = createWorkspaceTabsStore(activeFileStore)

// Idle-session cleanup: drop that session's own tab file; every other session's tabs are untouched.
onSessionExpired(({ id, storeId }) => {
  if (!storeId) return
  try { void createFiles(storage.workspaces.store(storeId)).remove(tabsFile(id)).catch(() => {}) } catch { /* the workspace is unavailable */ }
})
