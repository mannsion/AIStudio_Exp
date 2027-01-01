import type { MiddlewarePlugin } from '../../../contracts/plugins.ts'
import { PLUGIN_CONTRACT_VERSION } from '../../../contracts/plugins.ts'
import type { UsageCounters } from '../../../contracts/jobs.ts'

/**
 * Usage and cost counters per provider and per workspace, in memory only
 * (a restart forgets them; nothing is written to disk or logs). Counts every
 * final attempt, failures and throttles, and adds the token/cost usage the
 * upstream reported. Workspace counters are only ever exposed to that
 * workspace's own view.
 */

export type AccountingPlugin = MiddlewarePlugin & {
  providers(): Record<string, UsageCounters>
  workspace(id: string): UsageCounters
  forgetWorkspace(id: string): void
}

export function emptyUsage(): UsageCounters {
  return { requests: 0, failed: 0, throttled: 0, inputTokens: 0, outputTokens: 0, costUsd: 0 }
}

export function createAccountingMiddleware(): AccountingPlugin {
  const byProvider = new Map<string, UsageCounters>()
  const byWorkspace = new Map<string, UsageCounters>()
  function counters(map: Map<string, UsageCounters>, key: string): UsageCounters {
    let entry = map.get(key)
    if (!entry) { entry = emptyUsage(); map.set(key, entry) }
    return entry
  }
  return {
    contractVersion: PLUGIN_CONTRACT_VERSION,
    id: 'accounting',
    version: '1.0.0',
    kind: 'middleware',
    capabilities: { scope: 'both' },
    providers() {
      return Object.fromEntries([...byProvider].map(([key, value]) => [key, { ...value }]))
    },
    workspace(id) {
      return { ...(byWorkspace.get(id) ?? emptyUsage()) }
    },
    forgetWorkspace(id) {
      byWorkspace.delete(id)
    },
    hooks: {
      onSettle(_lane, outcome) {
        const targets = [counters(byProvider, outcome.provider)]
        if (outcome.workspaceId) targets.push(counters(byWorkspace, outcome.workspaceId))
        for (const entry of targets) {
          if (outcome.status === 429) entry.throttled++
          if (!outcome.final) continue
          entry.requests++
          if (!outcome.ok) entry.failed++
          entry.inputTokens += outcome.usage?.input ?? 0
          entry.outputTokens += outcome.usage?.output ?? 0
          entry.costUsd += outcome.costUsd ?? 0
        }
      },
    },
  }
}
