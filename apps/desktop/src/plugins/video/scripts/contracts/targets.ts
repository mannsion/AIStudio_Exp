/**
 * Video › Scripts' agent: its ids, and the tool names of each toolset. The catalog (`app/catalog`), the docs contract
 * (agent-docs.ts) and the server (server/agent/) all use these lists; tests compare them.
 */
export const SCRIPTS_AGENT = 'video-scripts'
export const SCRIPTS_SUBJECT = 'scripts-session'

export const SCRIPTS_TOOLS = {
  /** reading the script and the work, and pointing the user at something */
  'video-scripts-core': ['read_script', 'read_shot', 'look', 'set_flow', 'show', 'queue'],
  /** Bit's plan and notes, the story and its scenes one at a time */
  'video-scripts-story': ['plan', 'note', 'set_story', 'set_conditions', 'add_scene', 'set_scene', 'remove_scene'],
  /** the World: characters, objects and places, their appearances and a place's zones */
  'video-scripts-world': ['add_entity', 'set_entity', 'remove_entity', 'add_appearance', 'set_appearance', 'add_zone'],
  /** the shots: their events, lines, camera and length, and a scene's start state */
  'video-scripts-shots': ['add_shot', 'set_shot', 'set_events', 'remove_shot', 'set_prop', 'set_start'],
  /** making: drawings, frames, takes and their finishing runs */
  'video-scripts-make': ['draw', 'draw_sheet', 'edit_drawing', 'compose_frame', 'judge', 'render', 'discard_takes', 'finish_take', 'stitch_film', 'loras', 'adult_loras', 'set_engines', 'scout_models', 'install_model'],
  /** Bit drives the script toward a goal, says where it is and hands it back */
  'video-scripts-drive': ['drive', 'drive_status', 'hand_over'],
} as const

export type ScriptsToolset = keyof typeof SCRIPTS_TOOLS
export const SCRIPTS_TOOLSETS = Object.keys(SCRIPTS_TOOLS) as ScriptsToolset[]

/** The attribute every Bit target on the page carries ("shot:<id>", "entity:<id>", "scene:<id>", "view:<id>"). */
export const SCRIPTS_ATTR = 'data-scripts'
export const scriptsTarget = {
  view: (id: string) => `view:${id}`,
  scene: (id: string) => `scene:${id}`,
  shot: (id: string) => `shot:${id}`,
  entity: (id: string) => `entity:${id}`,
  drawing: (id: string) => `drawing:${id}`,
  take: (id: string) => `take:${id}`,
}
