import type { AgentFocus } from '~/lib/agents/focus'
import type { H3PoseJson } from '~/lib/video/types'
import type { MediaItem, ScratchChange, H3RecipeId } from '~/plugins/video/scratch/contracts/types'
import type { PlaceRole } from '~/plugins/video/scratch/contracts/targets'
import type { PlaceOptions } from '~/plugins/video/scratch/domain/place'
import {
  placeScratchInRow, retimeScratchGuide, unplaceScratchInRow,
  cancelScratchTake, stopScratchAll, changeScratch, cleanScratchSound, continueScratchTake, createScratch, cutScratchClip, takeScratchAsReference, continueScratchVideo, recutScratchStart, recutScratchLook, deleteScratch, deleteScratchMedia, deleteScratchTake,
  editScratchPicture, extractScratchFrame, importScratchPictures, keepScratchTake, makeScratchMusic, makeScratchPicture, prepareScratchCheckpoint, renameScratchMedia,
  renderScratch, renderScratchRow, setScratchAuto, setScratchRunRecipe, redoScratchFrom, reuseScratchTake, stitchScratch, chooseScratchTake, uploadScratchFiles, setScratchFocus,
} from './api'

/** A call's answer that holds media: a list, or an object holding one (the server functions return either shape). */
export function mediaOf(answer: unknown): MediaItem[] {
  if (Array.isArray(answer)) return answer as MediaItem[]
  if (answer && typeof answer === 'object') {
    const record = answer as Record<string, unknown>
    if (Array.isArray(record.media)) return record.media as MediaItem[]
    if (typeof record.id === 'string' && typeof record.kind === 'string') return [answer as MediaItem]
  }
  return []
}

/**
 * Every server call the Scratch page makes, one place (the shapes mirror `ScratchService`, server/service-types.ts, with the
 * session id beside the input). The page wraps them in its context's `run`, which reads the session again after.
 */
export const scratchCalls = {
  create: (input: { name?: string; from?: string; kind?: 'string' | 'test' }) => createScratch({ data: input }),
  setFocus: (sessionId: string, focus: AgentFocus) => setScratchFocus({ data: { sessionId, focus } }),
  remove: (sessionId: string) => deleteScratch({ data: { sessionId } }),
  change: (sessionId: string, change: ScratchChange, expectedRevision?: number) =>
    changeScratch({ data: { sessionId, change, ...(expectedRevision === undefined ? {} : { expectedRevision }) } }),

  /** Pictures of the app (their refs) copied into the bin, keeping their metadata. */
  importPictures: async (sessionId: string, pictures: { source: string; ref: string }[]) => mediaOf(await importScratchPictures({ data: { sessionId, pictures } })),
  upload: async (sessionId: string, files: File[]) => mediaOf(await uploadScratchFiles(sessionId, files)),
  makePicture: async (sessionId: string, input: { prompt: string; count?: number; aspect?: string; width?: number; height?: number; pose?: H3PoseJson | null; seed?: number | null; label?: string }) =>
    mediaOf(await makeScratchPicture({ data: { sessionId, ...input } })),
  makeMusic: async (sessionId: string, input: { caption: string; lyrics: string; seconds: number; seed?: number | null; label?: string }) =>
    mediaOf(await makeScratchMusic({ data: { sessionId, ...input } })),
  prepareCheckpoint: (name: string) => prepareScratchCheckpoint({ data: { name } }),
  editPicture: async (sessionId: string, input: { source: string; instruction: string; references?: string[]; seed?: number | null }) =>
    mediaOf(await editScratchPicture({ data: { sessionId, ...input } })),
  extractFrame: async (sessionId: string, input: { take: string; at: number | 'last' }) => mediaOf(await extractScratchFrame({ data: { sessionId, ...input } })),
  cutClip: async (sessionId: string, input: { take: string; from: number; to: number }) => mediaOf(await cutScratchClip({ data: { sessionId, ...input } })),
  continueVideo: (sessionId: string, rowId: string) => continueScratchVideo({ data: { sessionId, rowId } }),
  recutStart: (sessionId: string, rowId: string) => recutScratchStart({ data: { sessionId, rowId } }),
  recutLook: (sessionId: string, rowId: string) => recutScratchLook({ data: { sessionId, rowId } }),
  takeAsReference: async (sessionId: string, rowId: string, takeId: string) => mediaOf(await takeScratchAsReference({ data: { sessionId, rowId, takeId } })),
  renameMedia: (sessionId: string, mediaId: string, label: string) => renameScratchMedia({ data: { sessionId, mediaId, label } }),
  deleteMedia: (sessionId: string, mediaId: string, force?: boolean) => deleteScratchMedia({ data: { sessionId, mediaId, ...(force ? { force } : {}) } }),
  /** A bin item into a row in a role of the string's mode; a role (one item, else all) out of a row; a guide moved. */
  placeInRow: (sessionId: string, rowId: string, media: string, role: PlaceRole, options?: PlaceOptions) => placeScratchInRow({ data: { sessionId, rowId, media, role, ...(options ? { options } : {}) } }),
  unplaceInRow: (sessionId: string, rowId: string, role: PlaceRole, index?: number) => unplaceScratchInRow({ data: { sessionId, rowId, role, ...(index === undefined ? {} : { index }) } }),
  retimeGuide: (sessionId: string, rowId: string, index: number, at: number) => retimeScratchGuide({ data: { sessionId, rowId, index, at } }),

  render: (sessionId: string, input: { variations?: number; seed?: number | null } = {}) => renderScratch({ data: { sessionId, ...input } }),
  renderRow: (sessionId: string, rowId: string, opts: { variations?: number; seed?: number | null; recipe?: H3RecipeId } = {}) => renderScratchRow({ data: { sessionId, rowId, ...opts } }),
  /** H3Test's Auto run on or off, and a rerender from one video down (server-driven). */
  setAuto: (sessionId: string, on: boolean, recipe?: H3RecipeId) => setScratchAuto({ data: { sessionId, on, ...recipe ? { recipe } : {} } }),
  setRunRecipe: (sessionId: string, recipe: H3RecipeId) => setScratchRunRecipe({ data: { sessionId, recipe } }),
  redoFrom: (sessionId: string, rowId: string, recipe?: H3RecipeId) => redoScratchFrom({ data: { sessionId, rowId, ...recipe ? { recipe } : {} } }),
  chooseTake: (sessionId: string, rowId: string, takeId: string) => chooseScratchTake({ data: { sessionId, rowId, takeId } }),
  stitch: (sessionId: string) => stitchScratch({ data: { sessionId } }),
  cancelTake: (sessionId: string, takeId: string) => cancelScratchTake({ data: { sessionId, takeId } }),
  stopAll: (sessionId: string) => stopScratchAll({ data: { sessionId } }),
  keepTake: (sessionId: string, takeId: string, kept: boolean) => keepScratchTake({ data: { sessionId, takeId, kept } }),
  cleanSound: (sessionId: string, takeId: string) => cleanScratchSound({ data: { sessionId, takeId } }),
  deleteTake: (sessionId: string, takeId: string) => deleteScratchTake({ data: { sessionId, takeId } }),
  reuseTake: (sessionId: string, takeId: string) => reuseScratchTake({ data: { sessionId, takeId } }),
  continueTake: (sessionId: string, takeId: string, audio: boolean) => continueScratchTake({ data: { sessionId, takeId, audio } }),
}
