import { stableContext } from '~/lib/stable-context'
import type { DrawingView, FilmSettings, FinishOp, ScriptsChange, ScriptsItem, ScriptsSession, ScriptsView } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import type { ItemIndex } from './derive-cache'

/** Everything the user can do on the page, bound to the open session; a failure is reported with a notice and not thrown. */
export type ScriptsActions = {
  change(change: ScriptsChange): Promise<void>
  changes(changes: ScriptsChange[]): Promise<void>
  /** `redraw`: a character's front made from words again (else words for a front it has are an edit of it) */
  draw(input: { entity: string; appearance: string; view: DrawingView; side: string | null; instruction?: string | null; redraw?: boolean }): Promise<void>
  editDrawing(input: { item: string; instruction: string }): Promise<void>
  composeFrame(input: { shot: string; role: 'first' | 'last'; instruction?: string | null; entities?: string[] }): Promise<void>
  drawSheet(input: { entity: string; appearance?: string | null }): Promise<void>
  render(input: { shots: string[]; takes?: number }): Promise<void>
  /** One new take of a shot, made from the script as it is now (it becomes the shot's take when it is done). */
  rerun(shotId: string): Promise<void>
  /** A finishing run of a ready take: a new take beside it (48 or 60 fps, a 2× upscale, its sound or faces redone). */
  finish(input: { take: string; op: FinishOp }): Promise<void>
  /** Stitches every shot's chosen take, in story order, into one film with the script's joins (or these). */
  stitch(input?: Partial<FilmSettings>): Promise<void>
  cancel(itemId: string): Promise<void>
  removeItem(itemId: string): Promise<void>
  upload(files: File[], target: ScriptsItem['for'] | null): Promise<void>
  /** Stops everything of the script: the drive, Bit's turn and every request waiting, all its queued and running work; says how much. */
  stopAll(): Promise<void>
}

/**
 * What every part of an open session reads. Two contexts, so a part that needs only the session id (the remembered view state)
 * never redraws for the view: `SessionContext` is the id and the actions, `StateContext` the view and what is derived from it. A
 * run's progress reaches neither: the parts that show it read it with `useJob` (hooks.ts, stores.ts).
 */
export type SessionContextValue = { sessionId: string; actions: ScriptsActions }

export type StateContextValue = {
  sessionId: string
  view: ScriptsView | null
  session: ScriptsSession | null
  items: ScriptsView['items']
  /** the items by id and each shot's takes, made once per list of items (derive-cache.ts) */
  index: ItemIndex
  derived: Map<string, DerivedShot>
  /** why a drawing no longer matches the World (`drawingStale`), remembered per item; null: it does, or it is no drawing */
  staleDrawing: (item: ScriptsItem) => string | null
  actions: ScriptsActions
  /** why the session could not be read (null: fine, or still loading) */
  error: string | null
}

export const SessionContext = stableContext<SessionContextValue | null>('video.scripts.session', null)
export const StateContext = stableContext<StateContextValue | null>('video.scripts.state', null)
