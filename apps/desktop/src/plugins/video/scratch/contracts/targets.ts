/**
 * Bit on Scratch: every element he may touch carries `data-scratch="<target>"` (the page's components set them; client/bit
 * reads them). A step's target is the exact value; its fallback a coarser one (`stage`, `timeline`, `cast`, `words`, `bin`,
 * `takes`) when the exact one is off screen. Tool names are fixed here so the server tools, the dock's views and Bit's acts agree.
 */
export const SCRATCH_ATTRIBUTE = 'data-scratch'

export const T = {
  header: 'header',
  name: 'name',
  task: 'task',
  mode: 'mode',
  aspect: 'aspect',
  duration: 'duration',
  seed: 'seed',
  loras: 'loras',
  lora: (name: string) => `lora:${name}`,
  config: 'config',
  render: 'render',
  queue: 'queue',
  /** The stage: the selected take playing, or the composition. */
  stage: 'stage',
  player: 'player',
  /** A take's live run (its ring), on its card and on the stage. */
  run: (takeId: string) => `run:${takeId}`,
  timeline: 'timeline',
  /** The ruler's end handle (the clip's length). */
  timelineEnd: 'timeline-end',
  lane: (lane: 'frames' | 'audio' | 'control' | 'shots') => `lane:${lane}`,
  slot: (slot: 'first' | 'last' | 'continue' | 'audio-at' | 'control' | 'mask') => `slot:${slot}`,
  guide: (index: number) => `guide:${index}`,
  /** A cut mark on the shots lane (shot 2…). */
  cut: (shot: number) => `cut:${shot}`,
  /** A pose rig key on the control lane. */
  key: (index: number) => `key:${index}`,
  cast: 'cast',
  castPicture: (index: number) => `cast-picture:${index}`,
  castVideo: (index: number) => `cast-video:${index}`,
  castAudio: (index: number) => `cast-audio:${index}`,
  words: 'words',
  field: (field: 'style' | 'soundscape' | 'music' | 'summary' | 'embeddings' | 'speakers') => `field:${field}`,
  shot: (shot: number) => `shot:${shot}`,
  line: (index: number) => `line:${index}`,
  /** The live "Sent prompt" panel. */
  sent: 'sent',
  bin: 'bin',
  media: (mediaId: string) => `media:${mediaId}`,
  /** The Make picture panel and its pose editor. */
  maker: 'maker',
  pose: 'pose',
  takes: 'takes',
  take: (takeId: string) => `take:${takeId}`,
  judge: (takeId: string) => `judge:${takeId}`,
} as const

/** Bit's toolset on Scratch (catalog id) and its tools, by name: the string's rows, their words, the first picture, the takes and the stitch. */
export const TOOLSETS = {
  scratch: 'video-scratch',
} as const

export const SCRATCH_TOOLS = [
  'read_scratch', 'write_prompt', 'write_section', 'set_line', 'remove_line', 'new_video', 'open_video', 'redo_from', 'stop_auto', 'run_status', 'use_reference', 'add_row', 'write_row', 'cut_to', 'uncut', 'set_speaker', 'say', 'unsay', 'set_row', 'move_row', 'remove_row', 'set_length',
  'make_picture', 'use_picture', 'start_auto', 'place', 'unplace', 'move_guide', 'render_row', 'choose_take', 'stitch', 'wait', 'cancel', 'delete_takes',
  'apply_script',
] as const
export type ScratchToolName = (typeof SCRATCH_TOOLS)[number]

/**
 * Bit's script writer (server/agent/writer.ts; agent doc toolsets/video-writer): a subagent of his turn on his model. Bit hands it
 * a task with `start` and reads its report with `report` (Conductor makes both); its own tools are `WRITER_TOOLS`. All of them
 * are in the video-scratch toolset's catalog entry, so the catalog and `/tools` decide whether Bit has a Writer.
 */
export const WRITER = { id: 'writer', label: 'Script writer', start: 'write_script', report: 'script_report' } as const
export const WRITER_TOOLS = ['read_string', 'plan_script', 'write_rows'] as const

/** The roles `place` puts a bin item in (and `unplace` takes it out of). */
export const PLACE_ROLES = ['first', 'last', 'guide', 'picture', 'video', 'audio', 'audio_at', 'continue', 'control', 'mask'] as const
export type PlaceRole = (typeof PLACE_ROLES)[number]
