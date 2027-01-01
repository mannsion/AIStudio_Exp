import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import { resources } from '~/lib/events/resources'
import { SCRIPTS_ROOT } from '../contracts/storage'
import type { FinishOp } from '../contracts/types'

/** A finished video of Video › Scripts as Video › Library lists it: a shot's chosen take, or a finished version made from it. */
export type ScriptsLibraryItem = {
  sessionId: string
  sessionName: string
  itemId: string
  /** The item's file revision (its files' cache key). */
  rev: number
  label: string
  /** The shot's number in story order (from 1), its name and its scene's title. */
  shot: number
  shotName: string
  sceneTitle: string
  /** How a finished version was made (48/60 fps, upscale, sound, faces); null for the chosen take itself. */
  finish: FinishOp | null
  createdAt: number
  seconds: number | null
  width: number | null
  height: number | null
  hasPoster: boolean
}

/** Video › Library's Scripts half: every script's shots' chosen takes and the finished versions made from them, newest first. */
export const listScriptsLibrary = createServerFn({ method: 'GET' }).handler(async (): Promise<ScriptsLibraryItem[]> => {
  const { scriptsService } = await import('~/plugins/video/scripts/server/instance')
  const out: ScriptsLibraryItem[] = []
  for (const summary of await scriptsService.list()) {
    const view = await scriptsService.view(summary.id).catch(() => null)
    if (!view) continue
    const { session, items } = view
    const byId = new Map(items.map((item) => [item.id, item]))
    // shots in story order: scenes in order, each scene's shots in order
    let number = 0
    for (const scene of session.scenes) {
      for (const shot of session.shots.filter((one) => one.scene === scene.id)) {
        number += 1
        if (!shot.chosenTake) continue
        const chosen = byId.get(shot.chosenTake)
        const made = items.filter((item) => item.kind === 'take' && item.state === 'ready' && item.media && (item.id === shot.chosenTake || item.finish?.from === shot.chosenTake))
        if (chosen && !made.includes(chosen)) continue
        for (const item of made) {
          out.push({
            sessionId: session.id, sessionName: session.name, itemId: item.id, rev: item.rev, label: item.label, shot: number, shotName: shot.name, sceneTitle: scene.title,
            finish: item.id === shot.chosenTake ? null : item.finish?.op ?? null, createdAt: item.createdAt,
            seconds: item.media?.seconds ?? null, width: item.media?.width ?? null, height: item.media?.height ?? null, hasPoster: true,
          })
        }
      }
    }
  }
  return out.sort((a, b) => b.createdAt - a.createdAt)
})

/** Video › Library's Scripts half (see listScriptsLibrary), refreshed by writes under Scripts' folder like its own queries. */
export const scriptsLibraryQuery = () => queryOptions({
  queryKey: ['video-scripts-library'], queryFn: () => listScriptsLibrary(), meta: { reads: [resources.files('workspace', `${SCRIPTS_ROOT}/`)] },
})
