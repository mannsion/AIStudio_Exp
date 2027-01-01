import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { ActiveImageInference, ImageInferenceConfig } from '~/lib/image-inference/config'
import type { SetupLevel } from '~/lib/picture-setup'
import type { DetailSession } from '../../contracts/detail'
import { editInferenceConfig } from '../../domain/edit-setup'
import { defaultBoardDeps, EDIT_ENGINE, type BoardDeps } from '../board-setup'
import type { DetailStore } from '../context'

/**
 * Image setup of a Detail session, on the server: the session's own model and LoRA tree on the one engine Image Edit runs
 * (Qwen-Image 2.1), under the workspace's picture levels for it, exactly as a Bulk board's (board-setup.ts, domain/edit-setup.ts).
 */
export function detailInferenceConfig(session: Pick<DetailSession, 'setup'>, workspace: readonly SetupLevel[] = []): ImageInferenceConfig {
  return editInferenceConfig(session.setup, workspace)
}

/** The engine a session's work runs on right now. */
export async function detailInference(store: DetailStore, sessionId: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: BoardDeps = defaultBoardDeps): Promise<ActiveImageInference> {
  const session = await store.session(sessionId)
  if (!session) throw new Error('This session no longer exists.')
  return await deps.resolve(detailInferenceConfig(session, await deps.workspace?.(EDIT_ENGINE) ?? []), docs)
}
