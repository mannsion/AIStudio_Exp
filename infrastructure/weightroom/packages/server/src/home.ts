import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { homeFromLocalEnv, resolveHome } from './access.ts'

export { type HomeInputs, resolveHome } from './access.ts'

/** WEIGHTROOM_HOME from configuration/local.env when running from source, if set. */
function localEnvHome(): string | undefined {
  try {
    return homeFromLocalEnv(readFileSync(fileURLToPath(new URL('../../../configuration/local.env', import.meta.url))), 'utf8')
  } catch {
    return undefined
  }
}

/** The home for this process. */
export function processHome(override?: string | null): string {
  const env: Record<string, string | undefined> = process.env
  const os = process.platform === 'win32' ? 'windows' : process.platform
  return resolveHome({ override: override || env.WEIGHTROOM_HOME || localEnvHome(), env, os })
}
