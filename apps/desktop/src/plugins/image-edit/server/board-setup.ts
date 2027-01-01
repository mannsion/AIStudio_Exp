import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { ActiveImageInference, ImageInferenceConfig } from '~/lib/image-inference/config'
import type { SetupLevel } from '~/lib/picture-setup'
import type { EditBoard } from '../contracts/types'
import { EDIT_ENGINE, editInferenceConfig } from '../domain/edit-setup'
import type { EditStore } from './context'

/**
 * Image setup of an edit board, on the server: the board's own model and LoRA tree on the one engine Image Edit runs
 * (Qwen-Image 2.1), under the workspace's picture levels for that engine (domain/edit-setup.ts: an empty model is the
 * workspace's, else the engine's default; the agent fields come down the same way), resolved into the engine its edits, fills
 * and enhancements run on.
 */
export { EDIT_ENGINE }

/** What setup needs from the app: the engine a configured choice resolves to, and the workspace's levels (loaded on use so this module stays light to import). */
export type BoardDeps = {
  resolve(config: ImageInferenceConfig, docs: Pick<AgentDocs, 'prompting' | 'policies'>): Promise<ActiveImageInference>
  /** The workspace's picture levels for an engine; none when left out. */
  workspace?(engine: string): Promise<SetupLevel[]>
}

export const defaultBoardDeps: BoardDeps = {
  resolve: async (config, docs) => (await import('~/server/image-inference/active')).resolveActiveImageInference(config, docs),
  workspace: async (engine) => (await import('~/server/picture-setup/workspace')).workspacePictureLevels(engine),
}

/** The board's image setup as the engine's configuration: edits run on the generation choice (its model and LoRAs). */
export function boardInferenceConfig(board: EditBoard, workspace: readonly SetupLevel[] = []): ImageInferenceConfig {
  return editInferenceConfig(board.setup, workspace)
}

/** The engine a board's work runs on right now. */
export async function boardInference(store: EditStore, boardId: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: BoardDeps = defaultBoardDeps): Promise<ActiveImageInference> {
  const board = await store.board(boardId)
  if (!board) throw new Error('This edit board no longer exists.')
  return await deps.resolve(boardInferenceConfig(board, await deps.workspace?.(EDIT_ENGINE) ?? []), docs)
}
