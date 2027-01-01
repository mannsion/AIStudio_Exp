import { createHmac } from 'node:crypto'

/**
 * What a host on the same machine needs to reach weightroom: where its home is, and a
 * single-use login code for the browser UI (AIStudio signs its iframe in with one). No runtime-specific
 * globals and no imports beyond node:crypto, so a Node/Vite/Nitro host can import this file
 * directly; home.ts and auth.ts build on it.
 */

export type HostOs = 'windows' | 'darwin' | 'linux' | (string & {})

export type HomeInputs = {
  override?: string | null
  env: Record<string, string | undefined>
  os: HostOs
}

const joinWith = (separator: string, ...parts: string[]) =>
  parts.map((part, index) => (index === 0 ? part.replace(/[\\/]+$/, '') : part.replace(/^[\\/]+|[\\/]+$/g, ''))).join(separator)

/**
 * Where the model library keeps its store, records, views, and state when the caller does not say:
 * unified under AIStudio's per-user cache directory.
 *
 *   override        `--home`, else WEIGHTROOM_HOME, else WEIGHTROOM_HOME in the repository's
 *                   configuration/local.env (the same file Docker Compose uses)
 *   Linux / BSD     $XDG_CACHE_HOME/aistudio/models, else ~/.cache/aistudio/models
 *   macOS           ~/Library/Caches/AIStudio/models
 *   Windows         %LOCALAPPDATA%\AIStudio\cache\models
 *
 * Pure (inputs passed in) so it is testable for every platform from any platform.
 */
export function resolveHome({ override, env, os }: HomeInputs): string {
  const explicit = override?.trim() || env.WEIGHTROOM_HOME?.trim()
  if (explicit) return explicit
  if (os === 'windows') {
    const local = env.LOCALAPPDATA || (env.USERPROFILE ? joinWith('\\', env.USERPROFILE, 'AppData', 'Local') : null)
    if (!local) throw new Error('Cannot find %LOCALAPPDATA%; set WEIGHTROOM_HOME.')
    return joinWith('\\', local, 'AIStudio', 'cache', 'models')
  }
  const home = env.HOME
  if (os === 'darwin') {
    if (!home) throw new Error('Cannot find $HOME; set WEIGHTROOM_HOME.')
    return joinWith('/', home, 'Library', 'Caches', 'AIStudio', 'models')
  }
  if (env.XDG_CACHE_HOME?.startsWith('/')) return joinWith('/', env.XDG_CACHE_HOME, 'aistudio', 'models')
  if (!home) throw new Error('Cannot find $HOME; set WEIGHTROOM_HOME.')
  return joinWith('/', home, '.cache', 'aistudio', 'models')
}

/** WEIGHTROOM_HOME from the text of a configuration/local.env file, if set. */
export function homeFromLocalEnv(text: string): string | undefined {
  const line = text.split('\n').find((item) => /^\s*WEIGHTROOM_HOME\s*=/.test(item))
  return line?.split('=').slice(1).join('=').trim().replace(/^["']|["']$/g, '') || undefined
}

/** The API token's path inside a home (`state/api.token`, mode 0600). */
export function tokenPath(home: string, os: HostOs): string {
  return joinWith(os === 'windows' ? '\\' : '/', home, 'state', 'api.token')
}

/** A login code for `GET /auth?code=…`: single use, valid five minutes, bound to this token. */
export function loginCode(token: string, issuedAt = Date.now()): string {
  return `${issuedAt}.${createHmac('sha256', token).update(`weightroom-login:${issuedAt}`).digest('base64url')}`
}
