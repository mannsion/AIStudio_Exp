import * as v from 'valibot'
import type { AppPolicies } from '../policies/schema'

/**
 * A tab in the center: a location (pathname + search) the user opened. The tab of the current
 * location is the active one; a preview tab is replaced by the next thing opened until it is kept.
 */
export type CenterTab = { path: string; preview?: boolean; usedAt: number }

/** Each tab session keeps its own tab list inside the workspace store (mirroring sessions start from a copy). */
export const tabsFile = (sessionId: string) => `ui/sessions/${sessionId}/tabs.json`
export const createCenterTabsSchema = (policies: AppPolicies) => v.pipe(v.array(v.strictObject({
  path: v.pipe(v.string(), v.startsWith('/'), v.maxLength(policies.validation.pathChars)),
  preview: v.optional(v.boolean()),
  usedAt: v.pipe(v.number(), v.finite()),
})), v.maxLength(policies.validation.tabLimit.max))
