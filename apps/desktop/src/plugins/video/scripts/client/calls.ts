import type { AgentFocus } from '~/lib/agents/focus'
import type { DrawingView, FilmSettings, FinishOp, ScriptFlow, ScriptsChange, ScriptsItem } from '../contracts/types'
import type { ActorInput } from './api'
import {
  cancelScriptsItem, changeScripts, changeScriptsBatch, composeScriptsFrame, createScripts, drawScripts, drawScriptsSheet, editScriptsDrawing, finishScriptsTake, getScriptsView, stitchScripts,
  getNewScriptsChoices, listScripts, removeScripts, removeScriptsItem, renderScripts, setScriptsFocus, stopScriptsAll,
} from './api'

/** The actor of a call from the page: the user, with the area in front (the journal's `area`). */
const user = (area: string | null | undefined): ActorInput => ({ by: 'user', area: area ?? null })

/**
 * Every server call the Scripts page makes, one place (the shapes mirror `ScriptsService`, server/service.ts, with the script id
 * first and the area in front last). The page wraps them in its provider's `actions`, which add the script and the area and read
 * the view again after.
 */
export const scriptsCalls = {
  list: () => listScripts(),
  view: (sessionId: string) => getScriptsView({ data: { sessionId } }),
  create: (input: { name: string; flow?: ScriptFlow; preset?: string; canvas?: { width: number; height: number } }, area?: string | null) =>
    createScripts({ data: { ...input, actor: user(area) } }),
  newChoices: () => getNewScriptsChoices(),
  stopAll: (sessionId: string, area?: string | null) => stopScriptsAll({ data: { sessionId, actor: user(area) } }),
  remove: (sessionId: string) => removeScripts({ data: { sessionId } }),
  change: (sessionId: string, change: ScriptsChange, area?: string | null) => changeScripts({ data: { sessionId, change, actor: user(area) } }),
  changes: (sessionId: string, changes: ScriptsChange[], area?: string | null) => changeScriptsBatch({ data: { sessionId, changes, actor: user(area) } }),
  draw: (sessionId: string, input: { entity: string; appearance: string; view: DrawingView; side: string | null; instruction?: string | null; redraw?: boolean }, area?: string | null) =>
    drawScripts({ data: { sessionId, ...input, actor: user(area) } }),
  editDrawing: (sessionId: string, input: { item: string; instruction: string }, area?: string | null) =>
    editScriptsDrawing({ data: { sessionId, ...input, actor: user(area) } }),
  drawSheet: (sessionId: string, input: { entity: string; appearance?: string | null }, area?: string | null): Promise<ScriptsItem[]> =>
    drawScriptsSheet({ data: { sessionId, ...input, actor: user(area) } }),
  composeFrame: (sessionId: string, input: { shot: string; role: 'first' | 'last'; instruction?: string | null; entities?: string[] | null }, area?: string | null) =>
    composeScriptsFrame({ data: { sessionId, ...input, actor: user(area) } }),
  render: (sessionId: string, input: { shots: string[]; takes?: number }, area?: string | null): Promise<ScriptsItem[]> =>
    renderScripts({ data: { sessionId, ...input, actor: user(area) } }),
  finish: (sessionId: string, input: { take: string; op: FinishOp }, area?: string | null): Promise<ScriptsItem> =>
    finishScriptsTake({ data: { sessionId, ...input, actor: user(area) } }),
  stitch: (sessionId: string, film?: Partial<FilmSettings>, area?: string | null): Promise<ScriptsItem> =>
    stitchScripts({ data: { sessionId, ...(film ? { film } : {}), actor: user(area) } }),
  cancel: (sessionId: string, itemId: string, area?: string | null) => cancelScriptsItem({ data: { sessionId, itemId, actor: user(area) } }),
  removeItem: (sessionId: string, itemId: string, area?: string | null) => removeScriptsItem({ data: { sessionId, itemId, actor: user(area) } }),
  setFocus: (sessionId: string, focus: AgentFocus) => setScriptsFocus({ data: { sessionId, focus } }),
}
