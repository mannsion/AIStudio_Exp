import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo, useSyncExternalStore } from 'react'
import { useAction } from '~/lib/hooks/use-action'
import { usePluginRemembered, usePluginRememberedJson } from '~/lib/plugins/host/context'
import type { PluginHost } from '~/lib/plugins/host/contracts'
import type { Character, Json, StageId } from '../../contracts/types'
import { knownParams } from '../../domain/params'
import { withLive } from '../../domain/view'
// registers the design, views and sculpt settings with domain/params (pure: no server code)
import '../../server/gen/params'
import { charactersApi, importSculpt } from '../api'
import { isStage, remembered } from '../paths'
import { characterQuery, liveQuery } from '../queries'

/** The character as the studio shows it: the stored record with the live run laid over it, and the live state itself. */
export function useCharacterView(id: string) {
  const stored = useQuery(characterQuery(id))
  const live = useQuery(liveQuery(id))
  const character = useMemo(() => stored.data ? withLive(stored.data, live.data) : null, [stored.data, live.data])
  return { character, live: live.data ?? null, error: stored.error, refetch: stored.refetch, pending: stored.isPending }
}

/**
 * Stages asked for by address (`?stage=`), by character, until the user chooses one there. The remembered choice alone is not
 * enough: on a slow first load the stored choices arrive after the page has opened and put the older stage back.
 */
const asked = new Map<string, StageId>()
const askedListeners = new Set<() => void>()
const subscribeAsked = (listener: () => void) => { askedListeners.add(listener); return () => { askedListeners.delete(listener) } }

/** Opens a character's studio on `stage` (the address asked for it); it holds until a stage is chosen there. */
export function askForStage(id: string, stage: StageId): void {
  if (asked.get(id) === stage) return
  asked.set(id, stage)
  for (const listener of askedListeners) listener()
}

/** The stage the studio shows for a character (remembered per character, so choosing one never opens another tab). */
export function useSelectedStage(id: string): [StageId, (stage: StageId) => void] {
  const [value, remember] = usePluginRemembered(remembered.stage(id), 'design')
  const wanted = useSyncExternalStore(subscribeAsked, () => asked.get(id) ?? null, () => null)
  const select = useCallback((stage: StageId) => {
    if (asked.delete(id)) for (const listener of askedListeners) listener()
    remember(stage)
  }, [id, remember])
  return [wanted ?? (isStage(value) ? value : 'design'), select]
}

/** The run of a stage the user chose to look at ('' follows the working, picked or newest run). */
export function useViewedRun(id: string, stage: StageId): [string, (runId: string) => void] {
  return usePluginRemembered(remembered.run(id, stage), '')
}

const NO_PARAMS: Record<string, Json> = {}
const isParams = (value: unknown): value is Record<string, Json> => typeof value === 'object' && value !== null && !Array.isArray(value)

/**
 * The settings the next run of a stage takes (only those the user changed; the rest are the stage's defaults). A remembered
 * setting the stage no longer has is left out, and goes from what is remembered with the next change.
 */
export function useNextParams(id: string, stage: StageId) {
  const [stored, remember] = usePluginRememberedJson(remembered.params(id, stage), NO_PARAMS, isParams)
  const values = useMemo(() => knownParams(stage, stored), [stage, stored])
  return [values, remember] as const
}

/** The same, read once outside React (Run all, which starts on whichever stage needs it). */
export function readNextParams(host: PluginHost, id: string, stage: StageId): Record<string, Json> {
  try {
    const value: unknown = JSON.parse(host.state.get(remembered.params(id, stage), '') || '{}')
    return isParams(value) ? knownParams(stage, value) : NO_PARAMS
  } catch { return NO_PARAMS }
}

/**
 * The studio's commands. Each keeps the cache current from what the server answers, so the screen never waits for the event to come
 * back; `busy` and `error` are the last command's.
 */
export function useCharacterActions(id: string) {
  const queryClient = useQueryClient()
  const action = useAction()
  const { run: act } = action
  const store = useCallback((next: Character) => queryClient.setQueryData(characterQuery(id).queryKey, next), [queryClient, id])
  const refresh = useCallback(async () => {
    await Promise.all([queryClient.invalidateQueries({ queryKey: characterQuery(id).queryKey }), queryClient.invalidateQueries({ queryKey: liveQuery(id).queryKey }),
      queryClient.invalidateQueries({ queryKey: ['characters', 'list'] })])
  }, [queryClient, id])
  const commands = useMemo(() => ({
    run: (stage: StageId, params?: Record<string, Json>, through?: StageId) => act(async () => { await charactersApi.run(id, stage, params, through); await refresh() }),
    cancel: (runId?: string) => act(async () => { await charactersApi.cancel(id, runId); await refresh() }),
    pick: (stage: StageId, runId: string) => act(async () => store(await charactersApi.pick(id, stage, runId))),
    setBrief: (patch: Parameters<typeof charactersApi.setBrief>[1]) => act(async () => store(await charactersApi.setBrief(id, patch))),
    rename: async (name: string) => { store(await charactersApi.rename(id, name)); await queryClient.invalidateQueries({ queryKey: ['characters', 'list'] }) },
    importSculpt: (file: File) => act(async () => { await importSculpt(id, file); await refresh() }),
  }), [act, id, refresh, store, queryClient])
  return { ...commands, busy: action.busy, error: action.error, clear: action.clear }
}
