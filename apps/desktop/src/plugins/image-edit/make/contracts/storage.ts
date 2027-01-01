/**
 * Where Image › Make keeps a session in the workspace: `<folder>/session.json` (settings,
 * conversation), `index.json` and `images/<id>/{image.png,metadata.json}`.
 */
export const SCRATCH_IMAGES = 'scratch/images'
export const sessionFolder = (sessionId: string) => `${SCRATCH_IMAGES}/${sessionId}/`

/** The workspace's engine line defaults and folders (one document, `ImageLibrary`); absent until the first is set. */
export const SCRATCH_LIBRARY = 'scratch/image-library.json'

/** The sessions agent's conversation: its one subject is the workspace itself (its store id), `<folder>/<id>/conversation.json`. */
export const SESSIONS_AGENT = 'scratch/image-sessions'
