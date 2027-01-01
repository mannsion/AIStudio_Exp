import { lstat, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { browserPolicy } from './configuration.ts'
import { createHandler } from './handler.ts'
import { BrowserPool } from './pool.ts'
import { strictUrlPolicy, type UrlPolicy } from './policy.ts'
import { searchEngines, type SearchEngine } from './search.ts'

/**
 * The browser service's entry point: token file, the Chromium pool, and the HTTP handler. See
 * `server/types.ts` for the full HTTP contract.
 */

async function exists(path: string): Promise<boolean> {
  try {
    await lstat(path)
    return true
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return false
    throw error
  }
}

function base64Url(bytes: Uint8Array): string {
  const base64 = btoa(String.fromCharCode(...bytes))
  return base64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

/** Temp file plus rename, so a crash mid-write never leaves a truncated token file. */
async function writeAtomic(path: string, text: string, mode: number) {
  const temporary = `${path}.${crypto.randomUUID()}.tmp`
  await writeFile(temporary, text, { encoding: 'utf8', mode })
  await rename(temporary, path)
}

/** Created once on first start; a restart reuses the same token. */
async function ensureToken(dataDir: string): Promise<string> {
  const path = `${dataDir}/api.token`
  if (!(await exists(path))) {
    const bytes = crypto.getRandomValues(new Uint8Array(32))
    await writeAtomic(path, `${base64Url(bytes)}\n`, 0o600)
  }
  return (await readFile(path, 'utf8')).trim()
}

export type CreateServerOptions = {
  policy?: UrlPolicy
  /** Default: duckduckgo, then bing (search.ts). */
  searchEngines?: SearchEngine[]
  maxSessions?: number
  launchOptions?: ConstructorParameters<typeof BrowserPool>[0]['launchOptions']
  sessionIdleMs?: number
  browserIdleMs?: number
  sessionWaitMs?: number
  hostGapMs?: number
}

export async function createServer(dataDir: string, options: CreateServerOptions = {}) {
  await mkdir(dataDir, { recursive: true, mode: 0o700 })
  const token = await ensureToken(dataDir)
  const pool = new BrowserPool({
    maxSessions: options.maxSessions ?? browserPolicy.pool.maxSessions,
    policy: options.policy ?? strictUrlPolicy,
    searchEngines: options.searchEngines ?? searchEngines(),
    launchOptions: options.launchOptions,
    sessionIdleMs: options.sessionIdleMs,
    browserIdleMs: options.browserIdleMs,
    sessionWaitMs: options.sessionWaitMs,
    hostGapMs: options.hostGapMs,
  })
  return { token, pool, handler: createHandler({ token, pool }) }
}

if (import.meta.main) {
  const dataDir = (process.env.BROWSER_DATA ?? '/data').replace(/\/+$/, '')
  const port = Number(process.env.BROWSER_PORT ?? 8792)
  const hostname = process.env.BROWSER_BIND ?? '0.0.0.0'
  // Set only when testing on a host without the Playwright browser bundle (e.g. the system's
  // own Chromium); the container always uses the Playwright image's bundled browser instead.
  const executablePath = process.env.BROWSER_CHROMIUM_PATH || undefined
  // --no-sandbox: Chromium's own process sandbox needs CAP_SYS_ADMIN (or the setuid sandbox
  // helper), which the container does not have (compose.yaml drops every capability). The
  // container's other isolation — its own network, read-only root filesystem, no capabilities,
  // RAM-only sessions — is the sandbox boundary instead.
  // channel 'chromium': the full browser in its new headless mode (the image ships it), which renders pages like a
  // person's Chromium; Playwright's default headless shell is a stripped-down build that some sites treat differently.
  const launchOptions = { headless: true as const, args: ['--no-sandbox'], ...(executablePath ? { executablePath } : { channel: 'chromium' }) }

  const { handler } = await createServer(dataDir, { launchOptions })
  console.log(`[browser] ready on :${port}`)
  Bun.serve({ port, hostname, idleTimeout: 0, fetch: handler })
}
