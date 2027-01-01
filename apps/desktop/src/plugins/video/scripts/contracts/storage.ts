/**
 * Where a Scripts session lives in the workspace (the `video/` storage root of the Video plugin):
 *   video/scripts/<session>/session.json          the session (contracts/types.ts ScriptsSession)
 *   video/scripts/<session>/journal.jsonl         what was done, by whom
 *   video/scripts/<session>/conversation.json     Bit's conversation
 *   video/scripts/<session>/pool/index.json       the items, newest first
 *   video/scripts/<session>/pool/<item>/item.json        the item (ScriptsItem)
 *   video/scripts/<session>/pool/<item>/r<rev>.<ext>     its file at a revision
 *   video/scripts/<session>/pool/<item>/r<rev>-<side>    a side file of that revision
 * and how the browser reads them (src/routes/api/scripts/$sessionId/…).
 */
export const SCRIPTS_ROOT = 'video/scripts'

export const sessionFolder = (sessionId: string) => `${SCRIPTS_ROOT}/${sessionId}/`
export const sessionFile = (sessionId: string) => `${sessionFolder(sessionId)}session.json`
export const journalFile = (sessionId: string) => `${sessionFolder(sessionId)}journal.jsonl`
export const conversationFile = (sessionId: string) => `${sessionFolder(sessionId)}conversation.json`
export const poolFolder = (sessionId: string) => `${sessionFolder(sessionId)}pool/`
export const indexFile = (sessionId: string) => `${poolFolder(sessionId)}index.json`
export const itemFolder = (sessionId: string, itemId: string) => `${poolFolder(sessionId)}${itemId}/`
export const itemRecordFile = (sessionId: string, itemId: string) => `${itemFolder(sessionId, itemId)}item.json`
export const itemFile = (sessionId: string, itemId: string, rev: number, ext: string) => `${itemFolder(sessionId, itemId)}r${rev}.${ext}`

/** A revision's side files: a take's poster and its first and last frames, a picture's small thumbnail, a take's saved latent. */
/** `sheet.png`: a take's contact sheet, nine time-stamped frames from its first to its last, for the self-check. */
export type ItemSide = 'thumb.jpg' | 'poster.jpg' | 'start.png' | 'middle.png' | 'end.png' | 'sheet.png' | 'latent.safetensors'
export const ITEM_SIDES: readonly ItemSide[] = ['thumb.jpg', 'poster.jpg', 'start.png', 'middle.png', 'end.png', 'sheet.png', 'latent.safetensors']
export const itemSideFile = (sessionId: string, itemId: string, rev: number, side: ItemSide) => `${itemFolder(sessionId, itemId)}r${rev}-${side}`

export const SCRIPTS_API = '/api/scripts/'
/** An item's file (`thumb`: a small picture, or a take's poster) at a revision. */
export const itemUrl = (sessionId: string, itemId: string, rev: number, thumb = false) =>
  `${SCRIPTS_API}${encodeURIComponent(sessionId)}/items/${encodeURIComponent(itemId)}?rev=${rev}${thumb ? '&thumb=1' : ''}`
export const itemSideUrl = (sessionId: string, itemId: string, rev: number, side: ItemSide) =>
  `${SCRIPTS_API}${encodeURIComponent(sessionId)}/items/${encodeURIComponent(itemId)}/side/${side}?rev=${rev}`
export const uploadUrl = (sessionId: string) => `${SCRIPTS_API}${encodeURIComponent(sessionId)}/upload`
