import { soundLibraryConversationFile, soundSessionConversationFile } from './storage'

/** Sound plugin agent profile, toolset and subject identifiers. */
export const SOUND_MAKE_PROFILE = 'sound-make'
export const SOUND_MAKE_TOOLSET = 'sound-make'
export const SOUND_SESSION_SUBJECT = 'sound-session'

export const SOUND_LIBRARY_PROFILE = 'sound-library'
export const SOUND_LIBRARY_TOOLSET = 'sound-library'
export const SOUND_LIBRARY_SUBJECT = 'sound-library'

export const soundSessionConversation = (subject: string) => soundSessionConversationFile(subject)
export const soundLibraryConversation = (subject: string) => soundLibraryConversationFile(subject)
