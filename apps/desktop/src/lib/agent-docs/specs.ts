import type { AgentDocSpec } from './catalog'
import { PROMPT_STYLES } from '../engines'

/**
 * The agent documents' contracts: which sections each document has, what kind of content each holds, which are
 * required and which values a template section may use. They ship with the code that reads the documents (here for the
 * shared ones, in each plugin's contracts for its own agents and tools), so a settings edit can never change them; the
 * documents' wording is what users edit, checked against these when saved.
 */

/** Shared documents: how turns are assembled, the image engine guide and the research tool. */
export const CORE_AGENT_DOCS: Record<string, AgentDocSpec> = {
  'session': {
    group: 'Shared',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: "The system prompt: the agent's own words and its tools' words. Keep what changes every turn out of it (it goes in Request), so the model server reuses its cached prefix.", values: { agent: "the agent's own instructions", tools: "its toolsets' instructions", conversation: 'the Conversation section, filled in (only when Request leaves it out)' } },
      { name: 'Request', kind: 'template', required: false, help: "The turn's user message: the agent's state, the conversation and the request.", values: { state: "the agent's State section, filled in", conversation: 'the Conversation section, filled in', request: 'the new request with its attachments' } },
      { name: 'Conversation', kind: 'template', required: true, help: 'How the summary of older messages and the newest messages are shown to the model.', values: { summary: 'the summary of older messages', recent: 'the newest messages' } },
      { name: 'Compaction', kind: 'template', required: true, help: 'What the model is asked when an old part of the conversation is folded into a summary.', values: { agent: 'Described in summaries as', keep: 'Summaries keep' } },
      { name: 'Compaction request', kind: 'template', required: true, help: 'The message that goes with that request, with the previous summary and the messages to fold in.', values: { summary: 'the previous summary', messages: 'the messages to fold in' } },
      { name: 'Steering', kind: 'template', required: false, help: 'How a message the user sends while the agent works reaches it (read before its next model request).', values: { text: "the user's message" } },
    ],
  },
  'engines/guide': {
    group: 'Shared',
    sections: [
      { name: 'Generation', kind: 'template', required: true, help: 'How the active image engine, model, LoRA stack and prompting rules are explained to an agent for making images.', values: { summary: 'engine · model (preset prompting) · LoRA stack · VAE', preset_label: 'the preset', engine_label: 'the generation engine', rules: "the preset rules and the engine's prompt rules, as bullets", quality_tags: 'quality tags added automatically', loras: 'the LoRA stack, one line per LoRA with its strength and trigger words, in order', tree: "the tree's shape (base/group steps), empty for none", lora_edits: 'set when edits use the same stack too', guidance: 'set when negative prompts work (SDXL, and engines whose generate workflow takes a negative: Qwen-Image)', negative_default: 'the negative runs send when the agent writes none (recipe, else preset tags), empty for none', negative_tags: 'negative tags always used', example: "the preset's example prompt", sizes: "sizes Weightroom recommends for the model, with their basis", video_sizes: "MiniMax H3's shapes at this model's own size (\"2688×1536 (16:9)\"…), for a picture that becomes a video's first frame", size: 'the size runs here draw at when one asks for none (a session\'s /config Size, else the model\'s native size); empty where the State says it', refine: 'set when runs make a second pass (enlarge the drawn picture and redraw it lightly: /config → Second pass)', refine_scale: 'how many times larger the second pass makes the picture (1.5)', refine_strength: 'how much the second pass redraws (0.35; 1 would redraw everything)', refine_upscaler: 'how the second pass enlarges the picture ("art upscaler", "photo upscaler, automatic", "latent upscale")', face: 'set when runs make a face pass (a detector finds the faces and each is redrawn at a size the model draws well: /config → Face pass)', face_strength: 'how much the face pass redraws a face (0.4; 1 would redraw it entirely)', output_size: 'the size images come out at after the second pass, empty when the drawn size is not known here', lora_docs: 'the LoRA docs section, filled in once per LoRA in the stack and joined', clip_skip: 'the clip skip runs use (SDXL), empty for engines without one', steps: 'the steps the model is set up for (/config Steps or its preset), empty when runs use the model recipe or the engine default', recipe: 'set when a sampling recipe applies', recipe_steps: 'the recipe steps', recipe_sampler: 'the sampler runs send, empty when unknown', recipe_cfg: 'the cfg runs send, empty when unknown', recipe_scheduler: 'the named scheduler the recipe sets ("karras"), empty when it sets none', recipe_exact: 'set when the app plans the exact step schedule of each image (Qwen-Image)', recipe_basis: 'where the recipe comes from, in plain words', recipe_warnings: 'profile warnings of the model and LoRAs, as bullets', prompt_cap: 'the most of a prompt the engine reads ("1,000 tokens (about 800 words)"), empty for engines without a cap', model_docs: 'the Model docs section, filled in for the model itself', about: "the engine's description and what the preset doc says about its models", sampling: 'what every run sends (sampler, scheduler, cfg…)', model_rules: 'rules promoted in this workspace for this model, as bullets', lora_rules: 'rules promoted in this workspace for the LoRAs in the stack, one block per LoRA with rules', card_prompting: "the user's own words on how to prompt this model from its card (picture setup: prompting from the card), empty for none", loras_free: 'set when the agent chooses the LoRAs itself (the default); the guide adds nothing for it', loras_keep: 'set when the user fixed the LoRAs in /config: the agent must not change the stack (the LoRA tools refuse)', loras_none: 'set when LoRAs are off for the agent: no LoRA is used, so the guide says nothing about them' } },
      { name: 'Edits', kind: 'template', required: true, help: 'How editing is explained: the edit engine, how it edits (instructions or a redraw with denoise) and its rules.', values: { edit_prompt_cap: 'the most of an instruction the edit engine reads, empty for engines without a cap', edit_engine_label: 'the edit engine', edit_usage: 'its Edit usage', edit_rules: 'its Edit rules, as bullets', engine_label: 'the generation engine', separate: 'set when edits use another engine, model or LoRA stack', edit_summary: 'edit engine · model · LoRA stack', plain_instructions: 'set when generation writes tags or phrases but edits follow instructions', edit_loras: 'the edit LoRA stack, one line per LoRA (separate edits)', edit_tree: "the edit tree's shape, when edits have their own", denoise: 'set for img2img edits', denoise_min: 'lowest denoise', denoise_max: 'highest denoise', denoise_default: 'default denoise', edit_lora_docs: "every LoRA's docs in the edit stack, joined" } },
      { name: 'LoRA docs', kind: 'template', required: true, help: "How a LoRA's model page (its whole text, trigger words, base model, tags and example prompts) is shown to an agent (rendered once per LoRA in the stack).", values: { lora: 'the LoRA', text: "its whole model page (description, every version's notes, details)", base_model: 'the base model as the source writes it', trigger_words: 'its trigger words, comma-joined', tags: 'its tags, comma-joined', examples: 'the first example prompts with settings and LoRAs', more_examples: 'how many more example prompts the page has', notes: 'what the model assistant learned about it: one bullet per research note (verdict, topic, text, prompting, strength), empty for none', learned: "the model assistant's profile of it, one bullet each: what it is, how to prompt it, its trigger words, its warnings; empty until the assistant has read it" } },
      { name: 'Model docs', kind: 'template', required: false, help: "How the model's own page (its whole text, trigger words, base model, tags and example prompts with their settings) is shown to an agent.", values: { model: 'the model', text: "its whole model page (description, every version's notes, details)", base_model: 'the base model as the source writes it', trigger_words: 'its trigger words, comma-joined', tags: 'its tags, comma-joined', examples: 'the first example prompts with settings and LoRAs', more_examples: 'how many more example prompts the page has', notes: 'what the model assistant learned about it: one bullet per research note (verdict, topic, text, prompting, strength), empty for none', learned: "the model assistant's profile of it, one bullet each: what it is, how to prompt it, its trigger words, its warnings; empty until the assistant has read it" } },
      { name: 'Prompt kind', kind: 'template', required: true, help: 'How prompts are described for models that read tags, short phrases or full prose.', values: { tags: 'set when the preset writes tags', phrases: 'set when it writes short phrases', prose: 'set when it writes a paragraph' } },
    ],
  },
  'judges/picture': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'The picture judge\'s system prompt: what to describe and how to answer (one JSON object). The judge runs on every imported picture (Settings › Plugins › Image › Picture judge).' },
      { name: 'Request', kind: 'template', required: true, help: 'The message that goes with the picture.', values: { size: 'the picture\'s size in pixels ("1024×768"), empty when unknown' } },
    ],
  },
  'toolsets/research': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: "How the agent uses these tools; joins the agent's own instructions." },
      { name: 'Tool: ask_research', kind: 'template', required: true, help: 'What the model is told the ask_research tool does and when to use it.' },
    ],
  },
  'toolsets/agent-self': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'When an agent looks at its own setup or its recent turns, and how its session changes work (session only until promoted).' },
      { name: 'Tool: my_setup', kind: 'template', required: true, help: 'What the my_setup tool returns: its prompt by section, its toolsets, tools and subagents.' },
      { name: 'Tool: my_turns', kind: 'template', required: true, help: 'What the my_turns tool returns: its recent requests, what it kept of its thinking, its tool calls and their results.' },
      { name: 'Tool: revise_self', kind: 'template', required: true, help: 'What the revise_self tool does: rewrite one section of one of the agent docs for this session only.' },
      { name: 'Tool: my_revisions', kind: 'template', required: true, help: 'What the my_revisions tool lists: this session\'s section changes, with the reason each was made.' },
    ],
  },
}

/** Every image engine's own document (`engines/<engine>`): the catalog declares the engines, this their sections. */
export const ENGINE_DOC: AgentDocSpec = {
  group: 'Engines',
  sections: [
    { name: 'Description', kind: 'text', required: true, help: 'What the engine is and what it is good at; agents read it and /config shows it.' },
    { name: 'Settings hint', kind: 'text', help: 'A short hint about good settings (steps, guidance) for this engine.' },
    // Sizes now come from Weightroom per model (ModelSizes), not a fixed list per engine; retired so an old
    // customized doc that still has this section stays valid, but it is no longer required, shown or read.
    { name: 'Sizes', kind: 'fields', retired: true, help: 'Retired: sizes now come from Weightroom per model.' },
    { name: 'Prompt rules', kind: 'list', help: 'Rules every prompt for this engine follows, one per line.' },
    { name: 'Tag prompt rules', kind: 'list', help: 'Extra rules when the preset writes comma-separated tags.' },
    { name: 'Phrase prompt rules', kind: 'list', help: 'Extra rules when the preset writes short phrases.' },
    { name: 'Prose prompt rules', kind: 'list', help: 'Extra rules when the preset writes a prose paragraph.' },
    { name: 'Edit usage', kind: 'text', required: true, help: 'How to edit an image with this engine (what the edit tool expects).' },
    { name: 'Edit rules', kind: 'list', help: 'Rules for edits with this engine, one per line.' },
    { name: 'Edit extend', kind: 'text', help: 'Added after an edit\'s instruction when it extends the picture to a new shape (fit "extend": the whole picture stays and the engine draws the new space around it), so it is always filled; empty adds nothing.' },
    { name: 'Extract', kind: 'template', help: 'The instruction Video › Scripts sends to take one thing or person out of a picture onto a plain background, to make it an anchor; {{what}} is the thing to extract ("the red car"). Empty: the engine cannot extract.', values: { what: 'what to extract, in the user\'s words' } },
  ],
}

/** A prompting preset of an engine (`engines/<engine>/<preset>`). */
export const PRESET_DOC: AgentDocSpec = {
  group: 'Presets',
  sections: [
    { name: 'Short name', kind: 'text', help: 'What the workspace tree, Image › Make and session chips call this family\'s engine line: a few characters ("Illustrious", "NoobAI"). Left out: the title. An engine\'s own preset takes the engine\'s short name from app/catalog instead.' },
    { name: 'Extends', kind: 'text', help: "The preset this one builds on; leave empty for none. {{inherited}} in its lists keeps the parent's items. It also nests this engine line under that one in Image › Make." },
    { name: 'Families', kind: 'tags', help: 'The model families this preset is for, comma-separated.' },
    { name: 'Style', kind: 'text', choices: PROMPT_STYLES, help: 'How prompts are written: tags and phrases are comma-separated, prose is a paragraph. Left out: the parent\'s, else prose.' },
    { name: 'Quality tags', kind: 'tags', help: 'Tags added to every prompt, comma-separated.' },
    { name: 'Negative tags', kind: 'tags', help: 'Tags added to the negative prompt, comma-separated.' },
    { name: 'Sampling', kind: 'fields', help: 'Sampling settings for this preset, one per line as key: value.' },
    { name: 'Rules', kind: 'list', help: 'Prompting rules for this preset, one per line.' },
    { name: 'Learned rules', kind: 'list', help: "Rules for this preset's models that you keep here, one per line; they follow Rules. Edit or remove any." },
    { name: 'Example', kind: 'text', help: "An example prompt in this preset's style." },
    { name: 'Prompt length', kind: 'fields', help: 'How long a prompt should be: min and max (in tags or words).' },
  ],
}

/** Every sound/TTS engine's own document (`engines/<engine>`): how Bit designs voices, clones, directs delivery and tunes sampling. */
export const SOUND_ENGINE_DOC: AgentDocSpec = {
  group: 'Engines',
  sections: [
    { name: 'Description', kind: 'text', required: true, help: 'What the sound engine is, its variants and what it excels at; Bit reads it on every turn.' },
    { name: 'Settings hint', kind: 'text', help: 'Guidance on variants, sampling temperature, repetition penalty, sub-talker controls and loudness.' },
    { name: 'Prompting rules', kind: 'list', help: 'Rules for writing spoken scripts, punctuation, pacing, tags and multilingual text for this engine.' },
    { name: 'Performance & paralinguistics', kind: 'text', help: 'Concrete directing recipes for whispers, crying, laughing, sighing, shouting, fear, sarcasm, accents and melodic cadence.' },
    { name: 'Voice design rules', kind: 'list', help: 'How to write rich natural-language voice descriptions and keep character consistency.' },
    { name: 'Cloning rules', kind: 'list', help: 'Best practices for 3-second zero-shot voice cloning, ICL transcripts, emotional cloning and x-vector cross-lingual mode.' },
    { name: 'Emotional arcs & mixing', kind: 'text', help: 'Beat-splitting dynamic emotional transitions, per-beat gain/crossfades, whisper loudness preservation and post-processing.' },
    { name: 'Direction notes', kind: 'text', help: 'Extra notes on speakers, dialects, dialogues and deterministic quality checks.' },
  ],
}
