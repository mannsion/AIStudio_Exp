/**
 * Where Image Edit keeps a board in the workspace:
 *   edit/boards/<board id>/board.json                              name, description, image setup (EditBoard)
 *   edit/boards/<board id>/conversation.json                       the edit agent's conversation
 *   edit/boards/<board id>/index.json                              the gallery's catalog (EditIndex; rebuilt from the stacks when missing)
 *   edit/boards/<board id>/stacks/<stack id>/stack.json            one picture and its whole history (EditStack)
 *   edit/boards/<board id>/stacks/<stack id>/<version id>.png      a version's picture
 *   edit/boards/<board id>/stacks/<stack id>/<version id>.thumb.jpg  the thumbnail the browser made when it was imported (optional)
 * Board, stack and version ids are time-ordered UUIDs (lib/ids.ts): newest first is id order.
 */
export const EDIT_BOARDS = 'edit/boards'
export const boardFolder = (boardId: string) => `${EDIT_BOARDS}/${boardId}/`
export const boardFile = (boardId: string) => `${EDIT_BOARDS}/${boardId}/board.json`
export const conversationFile = (boardId: string) => `${EDIT_BOARDS}/${boardId}/conversation.json`
export const indexFile = (boardId: string) => `${EDIT_BOARDS}/${boardId}/index.json`
export const stackFolder = (boardId: string, stackId: string) => `${EDIT_BOARDS}/${boardId}/stacks/${stackId}/`
export const stackFile = (boardId: string, stackId: string) => `${EDIT_BOARDS}/${boardId}/stacks/${stackId}/stack.json`
export const versionImage = (boardId: string, stackId: string, versionId: string) => `${EDIT_BOARDS}/${boardId}/stacks/${stackId}/${versionId}.png`
export const versionThumb = (boardId: string, stackId: string, versionId: string) => `${EDIT_BOARDS}/${boardId}/stacks/${stackId}/${versionId}.thumb.jpg`

/** A version's picture as the browser fetches it: `?thumb=<edge>` for a thumbnail covering that many pixels. */
export const versionImageUrl = (boardId: string, stackId: string, versionId: string, thumb?: number) =>
  `/api/edit/${encodeURIComponent(boardId)}/${encodeURIComponent(stackId)}/${encodeURIComponent(versionId)}${thumb ? `?thumb=${thumb}` : ''}`
