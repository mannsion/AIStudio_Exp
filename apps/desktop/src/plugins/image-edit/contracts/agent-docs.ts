import type { AgentDocSpec } from '~/lib/agent-docs/catalog'
import { makeAgentDocs } from '../make/contracts/agent-docs'

/** What the edit agent's Instructions and State may use (server/agent/profile.ts fills them in). */
const EDIT_AGENT_VALUES = {
  board_name: 'the board name', board_description: 'what the board is for, in the user\'s words, empty when none',
  setup: "the board's Qwen-Image 2.1 setup in words: its model (or the engine's default) and its LoRA tree",
  stack_count: 'pictures (stacks) on the board', version_count: 'finished versions across all stacks',
  queue: 'what waits and runs in the work queue and what failed, or empty when the queue is idle',
  stacks: 'the newest stacks, one per line: id, name, where it came from, size, versions, queued and failed counts; ends with how many more there are',
}

/**
 * A reference tag is written `{{name}}`, the same as a template value, so the Detail docs write their examples as these
 * values and the app fills in the literal tag text.
 */
export const DETAIL_TAG_EXAMPLES: Record<string, string> = {
  name: '{{name}}', hat: '{{hat}}', car: '{{car}}', logo: '{{logo}}', outfit: '{{outfit}}', jacket: '{{jacket}}', pose: '{{pose}}',
}
const DETAIL_TAG_VALUES = Object.fromEntries(Object.keys(DETAIL_TAG_EXAMPLES).map((key) => [key, `the literal text {{${key}}} (an example reference tag, so an example can show it)`]))
const withTags = (sections: AgentDocSpec['sections']): AgentDocSpec['sections'] =>
  sections.map((section) => section.kind === 'template' ? { ...section, values: { ...section.values, ...DETAIL_TAG_VALUES } } : section)

/** What the Detail agent's Instructions and State may use (server/detail/agent/profile.ts fills them in). */
const DETAIL_AGENT_VALUES = {
  ...DETAIL_TAG_VALUES,
  session_name: 'the session name', session_description: "what the session is for, in the user's words, empty when none",
  setup: "the session's Qwen-Image 2.1 setup in words: its model (or the engine's default) and its LoRA tree",
  main: "the main picture: its version id, label, size and how many steps it is from the original, empty until a picture is set",
  main_vision: "what vision found in the main picture: people (left to right) and objects with where they are and their boxes in pixels, empty until a picture is set",
  reference_count: 'references in the session',
  references: 'the references, one per line: its {{name}}, size, note and what vision found in it',
  version_count: 'versions of the main picture across the whole history',
  queue: 'what waits and runs in the work queue and what failed, or empty when the queue is idle',
  versions: 'the newest versions, one per line: id, label, operation and parent, size or state, main and original marks; ends with how many older ones there are',
}

/** The Image plugin's agent documents: Make's image and sessions agents, the edit agent and the Detail agent (src/lib/agent-docs/specs.ts explains the contracts). */
export const imageEditAgentDocs: Record<string, AgentDocSpec> = {
  ...makeAgentDocs,
  'profiles/image-edit': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who the agent is and how it answers: the words that stay the same every turn (the values still work here, but what changes each turn belongs in State).', values: EDIT_AGENT_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What the agent is told about its board each turn, sent with the request; the app fills in the values. Attached versions arrive with the request itself.', values: EDIT_AGENT_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ],
  },
  'toolsets/image-edit': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: "How the agent uses these tools; joins the agent's own instructions.", values: { images: 'set when the model takes pictures (look is offered)' } },
      { name: 'Tool: images', kind: 'template', required: true, help: 'What the model is told the images tool (listing and finding the board\'s stacks) does and when to use it.' },
      { name: 'Tool: history', kind: 'template', required: true, help: 'What the model is told the history tool (one stack\'s versions) does and when to use it.' },
      { name: 'Tool: look', kind: 'template', required: true, help: 'What the model is told the look tool (shows a version\'s picture) does and when to use it.' },
      { name: 'Tool: edit', kind: 'template', required: true, help: 'What the model is told the edit tool (instruction edits with Qwen-Image 2.1 on one or many stacks, many instructions, seed variations, a reference picture, a new size or shape) does and when to use it.', values: { shots_max: 'the most instructions one call takes', batch_max: 'the most versions one call queues' } },
      { name: 'Tool: fill', kind: 'template', required: true, help: 'What the model is told the fill tool (a new size or shape whose new space the model fills) does and when to use it.' },
      { name: 'Tool: resize', kind: 'template', required: true, help: 'What the model is told the resize tool (plain scaling, no model) does and when to use it.' },
      { name: 'Tool: enhance', kind: 'template', required: true, help: 'What the model is told the enhance tool (model upscale to a size, then a light redraw of fine detail) does and when to use it.', values: { strength: 'the default redraw strength' } },
      { name: 'Tool: pick', kind: 'template', required: true, help: 'What the model is told the pick tool does and when to use it.' },
      { name: 'Tool: make_original', kind: 'template', required: true, help: 'What the model is told the make_original tool does and when to use it.' },
      { name: 'Tool: discard', kind: 'template', required: true, help: 'What the model is told the discard tool does and when to use it.' },
      { name: 'Tool: prune', kind: 'template', required: true, help: 'What the model is told the prune tool (keep only the originals, or the originals and picks, of many pictures) does and when to use it.', values: { batch_max: 'the most pictures one call prunes' } },
      { name: 'Tool: split', kind: 'template', required: true, help: 'What the model is told the split tool does and when to use it.' },
      { name: 'Tool: delete_images', kind: 'template', required: true, help: 'What the model is told the delete_images tool does and when to use it.' },
      { name: 'Tool: rename', kind: 'template', required: true, help: 'What the model is told the rename tool does and when to use it.' },
      { name: 'Tool: queue', kind: 'template', required: true, help: 'What the model is told the queue tool (the work queue: state, waiting, stopping) does and when to use it.' },
      { name: 'Tool: models', kind: 'template', required: true, help: "What the model is told the models tool (installed Qwen-Image 2.1 models and LoRAs, the board's setup) does and when to use it." },
      { name: 'Tool: setup', kind: 'template', required: true, help: "What the model is told the setup tool (the board's model and LoRAs) does and when to use it." },
    ],
  },
  'profiles/image-detail': {
    group: 'Agents',
    sections: withTags([
      { name: 'Instructions', kind: 'template', required: true, help: 'Who the agent is and how it answers: the words that stay the same every turn (the values still work here, but what changes each turn belongs in State).', values: DETAIL_AGENT_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What the agent is told about its session each turn, sent with the request; the app fills in the values. Attached pictures arrive with the request itself.', values: DETAIL_AGENT_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ]),
  },
  'toolsets/image-detail': {
    group: 'Tools',
    sections: withTags([
      { name: 'Instructions', kind: 'template', required: true, help: "How the agent uses these tools; joins the agent's own instructions.", values: { images: 'set when the model takes pictures (look is offered)', references_max: 'the most references one edit uses' } },
      { name: 'Tool: session', kind: 'template', required: true, help: "What the model is told the session tool (the name, main picture, versions, references, queue and setup) does and when to use it." },
      { name: 'Tool: look', kind: 'template', required: true, help: "What the model is told the look tool (shows the main picture, a version or a reference, with what vision found in it) does and when to use it." },
      { name: 'Tool: add_reference', kind: 'template', required: true, help: "What the model is told the add_reference tool (a named reference from a version or an attached picture) does and when to use it.", values: { references_max: 'the most references one edit uses' } },
      { name: 'Tool: rename_reference', kind: 'template', required: true, help: "What the model is told the rename_reference tool does and when to use it." },
      { name: 'Tool: note_reference', kind: 'template', required: true, help: "What the model is told the note_reference tool (what a reference is, in a few words) does and when to use it." },
      { name: 'Tool: remove_reference', kind: 'template', required: true, help: "What the model is told the remove_reference tool does and when to use it." },
      { name: 'Tool: edit', kind: 'template', required: true, help: "What the model is told the edit tool (an instruction edit of the main picture that places {{name}} references onto it; variations, identity-keeping) does and when to use it.", values: { batch_max: 'the most versions one call queues', references_max: 'the most references one edit uses' } },
      { name: 'Tool: turn_camera', kind: 'template', required: true, help: "What the model is told the turn_camera tool (the Multiple-Angles camera move) does and when to use it." },
      { name: 'Tool: pose', kind: 'template', required: true, help: "What the model is told the pose tool (the person takes the pose of a reference) does and when to use it." },
      { name: 'Tool: restage', kind: 'template', required: true, help: "What the model is told the restage tool (a new picture laid out like a reference by its depth, edges, line art, scribble or pose) does and when to use it." },
      { name: 'Tool: dress', kind: 'template', required: true, help: "What the model is told the dress tool (the person wears the outfit shown in a reference) does and when to use it." },
      { name: 'Tool: relight', kind: 'template', required: true, help: "What the model is told the relight tool (the same scene in other light) does and when to use it." },
      { name: 'Tool: extend', kind: 'template', required: true, help: "What the model is told the extend tool (a new shape whose new space the model fills) does and when to use it." },
      { name: 'Tool: next_scene', kind: 'template', required: true, help: "What the model is told the next_scene tool (the next moment or camera of the scene) does and when to use it." },
      { name: 'Tool: enhance', kind: 'template', required: true, help: "What the model is told the enhance tool (model upscale to a size, then a light redraw of fine detail) does and when to use it.", values: { strength: 'the default redraw strength' } },
      { name: 'Tool: resize', kind: 'template', required: true, help: "What the model is told the resize tool (plain scaling or cropping, no model) does and when to use it." },
      { name: 'Tool: make_main', kind: 'template', required: true, help: "What the model is told the make_main tool does and when to use it." },
      { name: 'Tool: undo', kind: 'template', required: true, help: "What the model is told the undo tool (the main picture goes back to its parent) does and when to use it." },
      { name: 'Tool: discard', kind: 'template', required: true, help: "What the model is told the discard tool does and when to use it." },
      { name: 'Tool: queue', kind: 'template', required: true, help: "What the model is told the queue tool (the work queue: state, waiting, stopping) does and when to use it." },
      { name: 'Tool: models', kind: 'template', required: true, help: "What the model is told the models tool (installed Qwen-Image 2.1 models and LoRAs, the session's setup) does and when to use it." },
      { name: 'Tool: setup', kind: 'template', required: true, help: "What the model is told the setup tool (the session's model and LoRAs) does and when to use it." },
    ]),
  },
}
