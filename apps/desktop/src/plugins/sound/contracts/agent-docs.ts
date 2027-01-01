import type { AgentDocSpec } from '~/lib/agent-docs/catalog'

const SOUND_MAKE_VALUES = {
  session_name: 'the session name',
  concept: 'what the session started with (optional starting idea)',
  folder: 'the folder path the session sits in, outermost first, empty at the root',
  engine: 'the active sound engine, variant and model override',
  engine_guide: 'the active sound engine guide (Qwen3-TTS capabilities, speakers, languages, prompting & cloning rules)',
  engines: 'every installed sound engine with its variants, speakers, languages and Weightroom-installed checkpoints',
  setup: 'the session effective setup (mode, language, speaker/voice, normalization, sampling defaults)',
  rules: 'the active session rules, nearest first (session own + inherited folder/library rules)',
  voices: 'the Workspace Voice Bank cast (id, name, language, duration, origin, description, transcript excerpt)',
  clip_count: 'total clips in this session',
  kept_count: 'kept clips in this session',
  current_clip: 'the current active clip id, label, duration and acoustic metrics',
  recent_clips: 'the newest clips in the session with exact duration, LUFS, peak, seed, mode and text',
  taste: 'what the user kept and yeeted in session reviews',
  running: 'what is currently generating in this session, empty when idle',
}

const SOUND_LIBRARY_VALUES = {
  engines: 'installed sound engines, variants, capabilities and Weightroom-installed models',
  library: 'folders (nested, with rules and setup) and sessions (id, name, concept, engine, clips)',
  voices: 'all voices in the Workspace Voice Bank (id, name, origin, language, duration, description)',
  session_count: 'total Sound › Make sessions in the workspace',
  folder_count: 'total folders in Sound › Make',
  voice_count: 'total voices in the Workspace Voice Bank',
}

const TOOL = (name: string, what: string) => ({
  name: `Tool: ${name}`,
  kind: 'template' as const,
  required: true,
  help: `What Bit is told the ${name} tool (${what}) does and when to use it.`,
})

/** Sound plugin agent document contracts (`profiles/sound-make`, `toolsets/sound-make`, `profiles/sound-library`, `toolsets/sound-library`). */
export const soundAgentDocs: Record<string, AgentDocSpec> = {
  'profiles/sound-make': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who Bit is inside a Sound › Make session and how he directs speech, voice design, cloning and audio finishing.', values: SOUND_MAKE_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What Bit sees about the session, active engine, Voice Bank cast, recent clips and acoustic metrics at every step.', values: SOUND_MAKE_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How Bit is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must preserve.' },
    ],
  },
  'toolsets/sound-make': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'How Bit uses the Sound › Make tools together (joined with profile Instructions).', values: { engine_guide: 'the active sound engine guide, rendered from engines/<id>' } },
      TOOL('generate_custom_voice', 'synthesize 1–4 takes using one of the engine built-in speakers with optional emotion/style instruction control on 1.7B'),
      TOOL('design_voice', 'invent a brand-new voice from a rich natural-language description (1.7B VoiceDesign), optionally auditioning multiple takes or saving straight to the Voice Bank'),
      TOOL('clone_voice', 'zero-shot voice clone from a saved Voice Bank voice or any clip in this session (full ICL with transcript or x-vector cross-lingual mode)'),
      TOOL('design_and_clone', 'two-stage workflow: design a fresh voice with 1.7B VoiceDesign, lock it with 1.7B Base create_voice_clone_prompt, and synthesize one or many consistent lines'),
      TOOL('generate_dialogue', 'synthesize a multi-speaker dialogue/scene in one GPU run with per-line voices, directions, pause gaps, cue timings and broadcast loudness'),
      TOOL('stitch_clips', 'assemble, trim, pace, crossfade and level multiple existing clips into one seamless clip'),
      TOOL('process_clip', 'non-destructively trim, normalize loudness, adjust tempo, apply fades or export a clip (WAV/MP3/FLAC/OGG/M4A)'),
      TOOL('inspect_clip', 'read exact deterministic acoustic measurements (seconds, LUFS, peak/RMS dBFS, silences, clipping, RTF, recipe, cues) for a clip'),
      TOOL('find_clips', 'search and filter clips in this session by text, label, mode, voice or kept status'),
      TOOL('select_clip', 'make a clip current, mark or unmark it as kept, rename it, or update its tags and notes'),
      TOOL('delete_clips', 'delete unwanted clips from this session'),
      TOOL('voices', 'list or read full details of saved voices in the Workspace Voice Bank'),
      TOOL('save_voice', 'promote any session clip (designed voice, upload, or favorite take) into the reusable Workspace Voice Bank'),
      TOOL('update_voice', 'update a saved voice name, description, reference transcript, language, tags or notes'),
      TOOL('delete_voice', 'remove a voice from the Workspace Voice Bank'),
      TOOL('engines', 'list installed sound engines, variants, built-in speakers, languages and Weightroom-installed checkpoints/fine-tunes'),
      TOOL('set_setup', 'change this session sound engine, variant (1.7b / 0.6b), Weightroom model override, default language, speaker, voice, normalization or sampling'),
      TOOL('set_rules', 'replace this session own rules (vocal style, language, loudness or casting rules)'),
      TOOL('tokenize_check', 'run Qwen3-TTS-Tokenizer-12Hz encode/decode inspection on a clip'),
    ],
  },
  'profiles/sound-library': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who Bit is on Sound Home, Make folders and the Workspace Voice Bank.', values: SOUND_LIBRARY_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What Bit sees about the workspace sound folders, sessions, Voice Bank cast and installed sound engines.', values: SOUND_LIBRARY_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How Bit is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must preserve.' },
    ],
  },
  'toolsets/sound-library': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'How Bit organizes Sound › Make folders/sessions and casts the Workspace Voice Bank.', values: { engine_guide: 'the active sound engine guide, rendered from engines/<id>' } },
      TOOL('create_session', 'create a new Sound › Make session with a name, concept, folder, engine/variant setup and rules'),
      TOOL('delete_session', 'delete a Sound › Make session'),
      TOOL('move_session', 'move a Sound › Make session into another folder or to the root'),
      TOOL('create_folder', 'create a folder in Sound › Make with inherited setup and rules'),
      TOOL('update_folder', 'rename, describe or move a Sound › Make folder'),
      TOOL('delete_folder', 'remove a Sound › Make folder (sessions and subfolders move up)'),
      TOOL('set_setup', 'set inherited sound engine, variant, model, language, normalization or sampling defaults on a folder, session or library defaults'),
      TOOL('set_rules', 'set inherited sound rules on a folder, session or library defaults'),
      TOOL('engines', 'list installed sound engines, variants, speakers, languages and Weightroom-installed checkpoints'),
      TOOL('voices', 'list or inspect voices in the Workspace Voice Bank'),
      TOOL('design_voice', 'design a brand-new voice with Qwen3-TTS 1.7B VoiceDesign and save it straight into the Workspace Voice Bank'),
      TOOL('update_voice', 'update a Voice Bank entry'),
      TOOL('delete_voice', 'delete a Voice Bank entry'),
    ],
  },
}
