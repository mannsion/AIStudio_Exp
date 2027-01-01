/**
 * Where Model Studio's LoRA Forge keeps its work in the workspace:
 *   studio/lora/library.json                                        lines' defaults and the folder tree (ForgeLibrary)
 *   studio/lora/sessions/<id>/session.json                          one session (ForgeSession)
 *   studio/lora/sessions/<id>/index.json                            the renders' summaries (rebuildable from the renders)
 *   studio/lora/sessions/<id>/conversation.json                     the forge agent's conversation
 *   studio/lora/sessions/<id>/renders/<render>/image.png            a render's picture (its `picture` block sits in render.json)
 *   studio/lora/sessions/<id>/renders/<render>/render.json          its recipe, scores and features (ForgeRender)
 *   studio/lora/sessions/<id>/renders/<render>/masks/<feature>.png  a feature's mask (white = the feature)
 *   studio/lora/sessions/<id>/traces/<render>.bin / .json           a render's trace (TraceHeader in the .json)
 *   studio/lora/sessions/<id>/hunts/<hunt>.json                     a trait hunt (ForgeHunt)
 *   studio/lora/fingerprints/<sha256>.json                          what a LoRA was found to do (Fingerprint)
 * Ids are time-ordered UUIDs (lib/ids.ts).
 */
export const STUDIO_LORA = 'studio/lora'
export const libraryFile = () => `${STUDIO_LORA}/library.json`
export const sessionsFolder = () => `${STUDIO_LORA}/sessions/`
export const sessionFolder = (sessionId: string) => `${STUDIO_LORA}/sessions/${sessionId}/`
export const sessionFile = (sessionId: string) => `${STUDIO_LORA}/sessions/${sessionId}/session.json`
export const indexFile = (sessionId: string) => `${STUDIO_LORA}/sessions/${sessionId}/index.json`
export const conversationFile = (sessionId: string) => `${STUDIO_LORA}/sessions/${sessionId}/conversation.json`
export const renderFolder = (sessionId: string, renderId: string) => `${STUDIO_LORA}/sessions/${sessionId}/renders/${renderId}/`
export const renderImage = (sessionId: string, renderId: string) => `${STUDIO_LORA}/sessions/${sessionId}/renders/${renderId}/image.png`
export const renderFile = (sessionId: string, renderId: string) => `${STUDIO_LORA}/sessions/${sessionId}/renders/${renderId}/render.json`
export const maskImage = (sessionId: string, renderId: string, featureId: string) => `${STUDIO_LORA}/sessions/${sessionId}/renders/${renderId}/masks/${featureId}.png`
export const traceData = (sessionId: string, renderId: string) => `${STUDIO_LORA}/sessions/${sessionId}/traces/${renderId}.bin`
export const traceHeaderFile = (sessionId: string, renderId: string) => `${STUDIO_LORA}/sessions/${sessionId}/traces/${renderId}.json`
export const huntFile = (sessionId: string, huntId: string) => `${STUDIO_LORA}/sessions/${sessionId}/hunts/${huntId}.json`
export const fingerprintFile = (sha256: string) => `${STUDIO_LORA}/fingerprints/${sha256}.json`

/** URLs the browser loads (each needs the tab session: wrap with `withTabSession`). */
export const renderImageUrl = (sessionId: string, renderId: string, thumb?: number) =>
  `/api/studio/${encodeURIComponent(sessionId)}/renders/${encodeURIComponent(renderId)}${thumb ? `?thumb=${thumb}` : ''}`
export const maskUrl = (sessionId: string, renderId: string, featureId: string) =>
  `/api/studio/${encodeURIComponent(sessionId)}/renders/${encodeURIComponent(renderId)}/masks/${encodeURIComponent(featureId)}`
export const traceUrl = (sessionId: string, renderId: string) =>
  `/api/studio/${encodeURIComponent(sessionId)}/traces/${encodeURIComponent(renderId)}`

/**
 * Merge Exp keeps its work beside the forge's:
 *   studio/merge/library.json                        the experiments' list and the current one (MergeLibrary)
 *   studio/merge/<id>/experiment.json                one experiment (MergeExperiment)
 *   studio/merge/<id>/renders.json                   its test renders (MergeRender[])
 *   studio/merge/<id>/renders/<render>.png           a render's picture
 *   studio/merge/<id>/conversation.json              the Merge agent's conversation
 * Ids are time-ordered UUIDs (lib/ids.ts).
 */
export const STUDIO_MERGE = 'studio/merge'
export const mergeLibraryFile = () => `${STUDIO_MERGE}/library.json`
export const mergeFolder = (experimentId: string) => `${STUDIO_MERGE}/${experimentId}/`
export const mergeExperimentFile = (experimentId: string) => `${STUDIO_MERGE}/${experimentId}/experiment.json`
export const mergeRendersFile = (experimentId: string) => `${STUDIO_MERGE}/${experimentId}/renders.json`
export const mergeRenderImage = (experimentId: string, renderId: string) => `${STUDIO_MERGE}/${experimentId}/renders/${renderId}.png`
export const mergeConversationFile = (experimentId: string) => `${STUDIO_MERGE}/${experimentId}/conversation.json`

/** The URL the browser loads a merge render from (needs the tab session: wrap with `withTabSession`). */
export const mergeRenderUrl = (experimentId: string, renderId: string, thumb?: number) =>
  `/api/studio/merge/${encodeURIComponent(experimentId)}/renders/${encodeURIComponent(renderId)}${thumb ? `?thumb=${thumb}` : ''}`
