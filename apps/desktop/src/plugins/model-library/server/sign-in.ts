import { loginCode } from '../../../../../../infrastructure/weightroom/packages/server/src/access'
import type { WeightroomSignIn } from '~/plugins/model-library/client/api'
import { START_WEIGHTROOM_COMMAND, weightroom, weightroomToken } from '~/server/weightroom/client'

/**
 * Weightroom's sign-in link for the Models view: a single-use, five-minute login code made from
 * its API token (the token never leaves the server; the code format is weightroom's own), or why
 * weightroom can't be shown.
 */
export async function weightroomSignIn(): Promise<WeightroomSignIn> {
  try {
    await weightroom().health()
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Weightroom isn't answering."
    return { ok: false, error: `${reason} Start it from the project folder: ${START_WEIGHTROOM_COMMAND}` }
  }
  const token = await weightroomToken()
  if (!token.ok) return { ok: false, error: token.error }
  return { ok: true, url: `/weightroom/auth?code=${encodeURIComponent(loginCode(token.token))}` }
}
