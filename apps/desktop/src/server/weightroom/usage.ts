import { modelFilesOf } from '../../lib/engines/model-files'
import { weightroom, type WeightroomClient } from './client'

/** How often a refused report is logged: every run reports, so a Weightroom that is down would otherwise fill the log. */
const WARN_EVERY_MS = 60_000
let warnedAt = 0

/**
 * Tells Weightroom which model files a ComfyUI graph loads (`POST api/usage`), so Storage counts them as asked for: models picked in a
 * session, LoRAs, VAEs and the converted copies an engine runs are not in any manifest. Fire and forget: it never waits, never throws and never
 * fails a run; a refusal is logged at most once a minute.
 */
export function reportModelUse(graph: unknown, client: Pick<WeightroomClient, 'reportUsage'> = weightroom(), now: () => number = Date.now): void {
  const names = modelFilesOf(graph)
  if (names.length === 0) return
  void (async () => {
    try {
      await client.reportUsage(names)
    } catch (error) {
      if (now() - warnedAt < WARN_EVERY_MS) return
      warnedAt = now()
      console.warn('[weightroom] could not report the models a run loads:', error instanceof Error ? error.message : error)
    }
  })()
}
