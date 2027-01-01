import type { ProxyToolset } from '../runs.ts'
import { browser } from './browser.ts'

/** Proxy toolsets by id; the app switches them per proxy agent (its PROXY_AGENTS catalog lists the same ids). */
export const PROXY_TOOLSETS: Record<string, ProxyToolset> = Object.fromEntries([browser].map((toolset) => [toolset.id, toolset]))
