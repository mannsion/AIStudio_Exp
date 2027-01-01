/**
 * Bit in Characters: one agent, one toolset and one subject, by name, so the manifest, the server's profile and tools, the catalog
 * entries and the docks' tool lines agree. His subject is the workspace's Characters library (its store id): one conversation per
 * workspace, `characters/bit/<workspace id>/conversation.json` (beside the characters' folders, which list only a `character.json`),
 * shown in the same dock on the Characters page and in every character's studio. The page in front reaches him as the subject's
 * agent focus (server/agent/front.ts).
 */
export const CHARACTERS_PROFILE = 'characters'
export const CHARACTERS_TOOLSET = 'characters'
export const LIBRARY_SUBJECT = 'characters-library'

/** Bit's conversation document, by the manifest's `{subject}` placeholder or the workspace's id. */
export const libraryConversationFile = (id: string) => `characters/bit/${id}/conversation.json`

/** Bit's tools in Characters (agent doc toolsets/characters has a `Tool: <name>` section for each). */
export const CHARACTER_TOOLS = ['make_character', 'read_character', 'set_brief', 'run_stage', 'wait', 'stop', 'pick_run', 'look', 'runs', 'delete_run'] as const
export type CharacterToolName = (typeof CHARACTER_TOOLS)[number]

/** The agent focus area the studio publishes; the Characters page publishes `home`. */
export const FOCUS_STUDIO = 'studio'
export const FOCUS_HOME = 'home'
