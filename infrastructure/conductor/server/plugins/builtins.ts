import { BUILTIN_PROVIDERS } from '../providers/index.ts'
import { researchAgentPlugin } from '../agents/toolsets/research.ts'
import { createAccountingMiddleware, type AccountingPlugin } from './middleware/accounting.ts'
import { createHeadroomMiddleware } from './middleware/headroom.ts'
import { createBackoffMiddleware, type BackoffPlugin } from './middleware/backoff.ts'
import { retryMiddleware } from './middleware/retry.ts'
import { createPluginHost, type PluginHost } from './host.ts'

/**
 * The built-in plugin set, constructed fresh per server (middleware holds
 * per-lane and per-workspace state): cloud dialects, the ComfyUI
 * engine, 429 backoff, adaptive headroom, retry policy, accounting and the AI-only
 * agent toolsets (research) that AIStudio agent turns run inside Conductor.
 */

export type BuiltinPlugins = { host: PluginHost; accounting: AccountingPlugin; backoff: BackoffPlugin }

export function createBuiltinPlugins(): BuiltinPlugins {
  const host = createPluginHost()
  const accounting = createAccountingMiddleware()
  const backoff = createBackoffMiddleware()
  for (const plugin of [...BUILTIN_PROVIDERS, backoff, createHeadroomMiddleware(), retryMiddleware, accounting, researchAgentPlugin]) host.registerBuiltin(plugin)
  return { host, accounting, backoff }
}
