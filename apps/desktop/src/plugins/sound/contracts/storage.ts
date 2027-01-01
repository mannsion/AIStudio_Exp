/** Workspace storage paths owned by the Sound plugin (all under `sound/` in the workspace's videos area). */
export const SOUND_ROOT = 'sound/'
export const SOUND_LIBRARY_FILE = 'sound/library.json'
export const SOUND_VOICES_ROOT = 'sound/voices'
export const SOUND_VOICES_FILE = 'sound/voices/voices.json'
export const SOUND_SESSIONS_ROOT = 'sound/sessions'
export const SOUND_BIT_ROOT = 'sound/bit'

export const soundSessionDir = (sessionId: string) => `${SOUND_SESSIONS_ROOT}/${sessionId}`
export const soundSessionFile = (sessionId: string) => `${SOUND_SESSIONS_ROOT}/${sessionId}/session.json`
export const soundSessionIndexFile = (sessionId: string) => `${SOUND_SESSIONS_ROOT}/${sessionId}/index.json`
export const soundSessionConversationFile = (sessionId: string) => `${SOUND_SESSIONS_ROOT}/${sessionId}/conversation.json`
export const soundClipDir = (sessionId: string, clipId: string) => `${SOUND_SESSIONS_ROOT}/${sessionId}/clips/${clipId}`
export const soundClipAudioFile = (sessionId: string, clipId: string, ext = 'wav') => `${SOUND_SESSIONS_ROOT}/${sessionId}/clips/${clipId}/clip.${ext}`
export const soundClipMetaFile = (sessionId: string, clipId: string) => `${SOUND_SESSIONS_ROOT}/${sessionId}/clips/${clipId}/metadata.json`

export const soundVoiceDir = (voiceId: string) => `${SOUND_VOICES_ROOT}/${voiceId}`
export const soundVoiceSampleFile = (voiceId: string) => `${SOUND_VOICES_ROOT}/${voiceId}/sample.wav`
export const soundLibraryConversationFile = (workspaceId: string) => `${SOUND_BIT_ROOT}/${workspaceId}/conversation.json`
