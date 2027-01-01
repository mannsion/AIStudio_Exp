import type { AgentDocSpec } from '~/lib/agent-docs/catalog'

/** What the forge agent's Instructions and State may use (server/agent/profile.ts fills them in). */
const FORGE_AGENT_VALUES = {
  session_name: 'the session name', concept: 'the concept prompt the session works on, empty when none yet', negative: 'the concept\'s negative prompt, empty when none',
  setup: "the session's Qwen-Image 2.1 setup in words: model, steps, size and sampler (the engine's own when unset)",
  rack: 'the LoRAs on the rack, one per line: loader name, strength, muted, block and component changes; empty when the rack is empty',
  mode: 'the mode the user has open: explore, dissect, trace, forge or hunt',
  renders: 'how many renders the session has, finished, running and queued',
  leaderboard: 'the best renders by concept score, one per line: id, score, the rack that made them; empty before any render is rated',
  selected: 'the selected render: id, recipe, concept score, its features with scores and whether it is traced; empty when none is selected',
  signatures: 'the session\'s signatures, one per line: id, name, feature, components, causal check; empty when none',
  drafts: 'the forge drafts, one per line: id, parts, rank, whether the Save form is filled or saved; empty when none',
  task: 'the explore or hunt task in progress (trial or render counts, best so far), or empty when none runs',
  status: 'the status card as the agent last set it: goal and checklist, or empty',
}

/** What the forge agent's rater sections may use (server/agent/work.ts fills them in). */
const FORGE_RATE_VALUES = {
  goal: 'what the picture is judged against: the session concept, or the rubric the agent gave',
  focus: 'a trait the rating should check especially, empty when none',
  concept: "the session's concept prompt",
  prompt: 'the prompt the picture was made with', negative: "the picture's negative prompt, empty when none", size: 'the picture\'s size in pixels, width by height',
  rack: 'the LoRAs the picture was made with, with strengths, or empty when it was made without any',
}
const FORGE_TRAIT_VALUES = {
  trait: 'the trait to judge: a name in a few words',
  rubric: 'what counts as the trait being right, the words the agent gave',
  phrase: 'the plain phrase that found the trait in the picture, empty for a whole-image trait',
  size: "the picture's size in pixels, width by height",
  crop: 'set when the picture shown is a crop around the trait, not the whole render',
}

/** What the merge agent's Instructions and State may use (server/merge/agent/profile.ts fills them in). */
const MERGE_AGENT_VALUES = {
  experiment_name: 'the experiment name',
  kind: 'what the experiment does: merging models, or merging LoRAs into one LoRA',
  architecture: 'the architecture the first source set (Krea 2, FLUX 3 Image Klein, Qwen-Image 2.1, FLUX.1, SDXL, generic), empty before any source',
  engine: 'the image engine test renders run on, empty when the architecture has none',
  sources: 'the sources of the experiment, one per line: letter, name, what it feeds, family, precision, quantization, trigger words; empty when none',
  recipe: 'the recipe in one line: method and parameters, base and inputs, input weights, the weight shape, bakes; empty before any source',
  weights: 'what the model component weight grid does, by band; empty when the model is not merged',
  candidates: 'the candidates, one per line: name, status, whether it is in RAM or dropped or saved by the user, recipe, scores; empty when none',
  ram: 'the RAM use of the merge engine against its budget, or that the engine is not running; empty when unknown',
  prompts: 'the test prompts, one per line: number, text, negative, seed; empty when none',
  setup: 'the test setup in words (size, steps, sampler, cfg); empty when the engine runs its own',
  tests: 'the test columns, one per line: how many prompts are rendered and the mean score; empty when no column is set',
  save_form: 'the Save form as the agent last filled it: candidate, name, version, number of previews; empty when not filled',
  status: 'the status card as the agent last set it: goal and checklist, or empty',
}

/** What the merge agent's rater sections may use (server/merge/agent/work.ts fills them in). */
const MERGE_RATE_VALUES = {
  goal: 'what the picture is judged against: its test prompt, or the rubric the agent gave',
  prompt: 'the prompt the picture was made with', negative: 'the negative prompt of the picture, empty when none', size: 'the size of the picture in pixels, width by height, empty when unknown',
}

/** What each of the merge agent's tool descriptions may use (server/merge/agent/tools.ts fills them in). */
const MERGE_TOOL_VALUES = {
  sources_max: 'the most sources one experiment holds', loras_max: 'the most LoRAs one recipe bakes or merges', sweep_max: 'the most candidates one sweep makes',
  prompts_max: 'the most test prompts one experiment holds', test_prompts: 'how many test prompts a set holds by default', rank_max: 'the largest rank a LoRA extracted or merged may have',
}

/** The Model Studio agents' documents (src/lib/agent-docs/specs.ts explains the contracts). */
export const modelStudioAgentDocs: Record<string, AgentDocSpec> = {
  'profiles/lora-forge': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who the agent is and how it answers: the words that stay the same every turn (the values still work here, but what changes each turn belongs in State).', values: FORGE_AGENT_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What the agent is told about its session each turn, sent with the request; the app fills in the values. Attached renders and LoRAs arrive with the request itself.', values: FORGE_AGENT_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ],
  },
  'toolsets/lora-forge': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: "How the agent uses these tools; joins the agent's own instructions.", values: { images: 'set when the model takes pictures (look is offered)' } },
      { name: 'Rate', kind: 'template', required: true, help: "The rater's system prompt (rate, explore trials): the turn's own model looks at one render in a fresh context and scores it against a goal.", values: FORGE_RATE_VALUES },
      { name: 'Rate request', kind: 'template', required: true, help: "The rater's request for one render; the picture is attached.", values: FORGE_RATE_VALUES },
      { name: 'Rate trait', kind: 'template', required: true, help: "The trait judge's system prompt (dissect scores, ablation and hunt ratings): one trait on a crop around it, or on the whole render.", values: FORGE_TRAIT_VALUES },
      { name: 'Rate trait request', kind: 'template', required: true, help: "The trait judge's request for one crop or render; the picture is attached.", values: FORGE_TRAIT_VALUES },
      { name: 'Tool: shelf', kind: 'template', required: true, help: 'What the model is told the shelf tool (the LoRAs it can use: installed, forged here, scout finds) does and when to use it.' },
      { name: 'Tool: rack_add', kind: 'template', required: true, help: 'What the model is told the rack_add tool (puts a LoRA on the rack) does and when to use it.', values: { rack_max: 'the most LoRAs the rack holds' } },
      { name: 'Tool: rack_set', kind: 'template', required: true, help: 'What the model is told the rack_set tool (a rack LoRA\'s strength and per-block strengths) does and when to use it.' },
      { name: 'Tool: rack_remove', kind: 'template', required: true, help: 'What the model is told the rack_remove tool does and when to use it.' },
      { name: 'Tool: rack_clear', kind: 'template', required: true, help: 'What the model is told the rack_clear tool does and when to use it.' },
      { name: 'Tool: setup', kind: 'template', required: true, help: "What the model is told the setup tool (the session's model, steps, size and sampler) does and when to use it." },
      { name: 'Tool: concept', kind: 'template', required: true, help: 'What the model is told the concept tool (the prompt the session works on) does and when to use it.' },
      { name: 'Tool: render', kind: 'template', required: true, help: 'What the model is told the render tool (renders the concept with the rack, one or several seeds) does and when to use it.' },
      { name: 'Tool: look', kind: 'template', required: true, help: 'What the model is told the look tool (shows a render\'s picture) does and when to use it.' },
      { name: 'Tool: rate', kind: 'template', required: true, help: 'What the model is told the rate tool (judges a render against the concept, or against a rubric) does and when to use it.' },
      { name: 'Tool: explore', kind: 'template', required: true, help: 'What the model is told the explore tool (the LoRA search task, one trial per call) does and when to use it.', values: { budget: 'the default number of trials', finalists: 'how many finalists go on to the strength sweep' } },
      { name: 'Tool: stop_task', kind: 'template', required: true, help: 'What the model is told the stop_task tool (ends the explore or hunt task) does and when to use it.' },
      { name: 'Tool: dissect', kind: 'template', required: true, help: 'What the model is told the dissect tool (names a render\'s features and segments each with SAM 3) does and when to use it.', values: { features_max: 'the most features one render takes' } },
      { name: 'Tool: trace', kind: 'template', required: true, help: 'What the model is told the trace tool (re-runs a render with the tracer inside the model) does and when to use it.' },
      { name: 'Tool: attribute', kind: 'template', required: true, help: 'What the model is told the attribute tool (ranks the LoRA components behind a feature) does and when to use it.', values: { components_top: 'how many top components it returns' } },
      { name: 'Tool: ablate', kind: 'template', required: true, help: 'What the model is told the ablate tool (renders with only, or without, chosen components) does and when to use it.' },
      { name: 'Tool: signature', kind: 'template', required: true, help: 'What the model is told the signature tool (keeps a feature\'s top components as a named signature) does and when to use it.' },
      { name: 'Tool: hunt', kind: 'template', required: true, help: 'What the model is told the hunt tool (the trait search task: many renders, traces and correlations) does and when to use it.', values: { renders_min: 'the fewest renders a hunt makes', renders_max: 'the most renders a hunt makes', held_out: 'prompts kept for the causal check' } },
      { name: 'Tool: forge', kind: 'template', required: true, help: 'What the model is told the forge tool (creates or updates a forge draft and its preview renders) does and when to use it.', values: { rank_max: 'the largest rank a forged LoRA may have' } },
      { name: 'Tool: forge_test', kind: 'template', required: true, help: 'What the model is told the forge_test tool (tests a draft on new prompts) does and when to use it.', values: { preview_prompts: 'how many test prompts a draft gets by default' } },
      { name: 'Tool: fill_save_form', kind: 'template', required: true, help: 'What the model is told the fill_save_form tool (fills the Save LoRA form for the user to check and save) does and when to use it.' },
      { name: 'Tool: scout_models', kind: 'template', required: true, help: 'What the model is told the scout_models tool (hands the model scout a task) does and when to use it.' },
      { name: 'Tool: scout_report', kind: 'template', required: true, help: 'What the model is told the scout_report tool (reads what the scout found) does and when to use it.' },
      { name: 'Tool: status', kind: 'template', required: true, help: 'What the model is told the status tool (sets the status card\'s goal and checklist, or marks a step) does and when to use it.' },
    ],
  },
  'profiles/merge-exp': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who the agent is and how it answers: the words that stay the same every turn (the values still work here, but what changes each turn belongs in State).', values: MERGE_AGENT_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What the agent is told about its experiment each turn, sent with the request; the app fills in the values.', values: MERGE_AGENT_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ],
  },
  'toolsets/model-merge': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: "How the agent uses these tools; joins the agent's own instructions.", values: { images: 'set when the model takes pictures (look, compare and rate are offered)', generation: 'the engine guide (Engines › Guide) for the test renders of the experiment, filled in', engine: 'the id of the engine test renders run on, empty when the architecture has none', renders: 'set when the experiment can render tests', line: 'the name of the engine line', sweep_max: 'the most candidates one sweep makes', test_prompts: 'how many test prompts a set holds by default' } },
      { name: 'Rate', kind: 'template', required: true, help: "The rater's system prompt (rate): the turn's own model looks at one test picture in a fresh context and scores it against its prompt or a rubric. It is not told which candidate made it.", values: MERGE_RATE_VALUES },
      { name: 'Rate request', kind: 'template', required: true, help: "The rater's request for one test picture; the picture is attached.", values: MERGE_RATE_VALUES },
      { name: 'Tool: models', kind: 'template', required: true, help: 'What the model is told the models tool (lists the installed files that can feed the experiment (models, text encoders, VAEs, LoRAs) with whether each fits) does and when to use it.' },
      { name: 'Tool: read_model', kind: 'template', required: true, help: 'What the model is told the read_model tool (reads one model page: description, trigger words, tags and, for a merge, its parents) does and when to use it.' },
      { name: 'Tool: add_source', kind: 'template', required: true, help: 'What the model is told the add_source tool (adds an installed file to the experiment as the next letter) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: remove_source', kind: 'template', required: true, help: 'What the model is told the remove_source tool (removes a source from the experiment) does and when to use it.' },
      { name: 'Tool: replace_source', kind: 'template', required: true, help: 'What the model is told the replace_source tool (puts another installed model behind a source letter, keeping every place it is wired) does and when to use it.' },
      { name: 'Tool: set_inputs', kind: 'template', required: true, help: 'What the model is told the set_inputs tool (sets which sources a component merges, their input weights and the base) does and when to use it.' },
      { name: 'Tool: set_method', kind: 'template', required: true, help: 'What the model is told the set_method tool (sets the merge method of a component and its parameters, or the rank of a LoRA merge) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: set_weights', kind: 'template', required: true, help: 'What the model is told the set_weights tool (changes the per-block, per-element weights: reset, preset, cells, curve, scale, default) does and when to use it.' },
      { name: 'Tool: set_component', kind: 'template', required: true, help: 'What the model is told the set_component tool (sets whether the text encoder or the VAE is the engine own, kept from a source or merged) does and when to use it.' },
      { name: 'Tool: bake_lora', kind: 'template', required: true, help: 'What the model is told the bake_lora tool (bakes a LoRA into the merge at a strength, or adds one to a LoRA merge) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: set_output', kind: 'template', required: true, help: 'What the model is told the set_output tool (sets the dtype, fast preview, device, seed and clamp of a candidate) does and when to use it.' },
      { name: 'Tool: tensors', kind: 'template', required: true, help: 'What the model is told the tensors tool (lists the tensors of a component with their block, element, shape and α) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: add_operation', kind: 'template', required: true, help: 'What the model is told the add_operation tool (adds an operation (a merge method) to the recipe graph) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: connect', kind: 'template', required: true, help: 'What the model is told the connect tool (links a source or an operation into an operation input or its base, or removes a link) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: remove_operation', kind: 'template', required: true, help: 'What the model is told the remove_operation tool (removes an operation from the recipe graph) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: set_operation', kind: 'template', required: true, help: 'What the model is told the set_operation tool (sets an operation: its method, label, parameters, or makes it the result) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: merge', kind: 'template', required: true, help: 'What the model is told the merge tool (merges the recipe into a new candidate in the RAM of the engine and waits for it) does and when to use it.' },
      { name: 'Tool: sweep', kind: 'template', required: true, help: 'What the model is told the sweep tool (merges several candidates in one go, varying strength, the default, a parameter or the preset) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: drop', kind: 'template', required: true, help: 'What the model is told the drop tool (drops candidates from the RAM of the engine; they merge again from their recipe when needed) does and when to use it.' },
      { name: 'Tool: set_prompts', kind: 'template', required: true, help: 'What the model is told the set_prompts tool (sets the test prompts and the test setup) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: render', kind: 'template', required: true, help: 'What the model is told the render tool (renders the test prompts on candidates and on the sources they came from, and waits) does and when to use it.' },
      { name: 'Tool: look', kind: 'template', required: true, help: 'What the model is told the look tool (shows one test picture with its prompt, seed and score) does and when to use it.' },
      { name: 'Tool: compare', kind: 'template', required: true, help: 'What the model is told the compare tool (shows the pictures of one prompt for several columns side by side) does and when to use it.' },
      { name: 'Tool: rate', kind: 'template', required: true, help: 'What the model is told the rate tool (judges a test picture against its prompt or a rubric and records the score) does and when to use it.' },
      { name: 'Tool: analyze', kind: 'template', required: true, help: 'What the model is told the analyze tool (runs a compare, decompose or contribution analysis and reads it back in words) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: plot', kind: 'template', required: true, help: 'What the model is told the plot tool (makes an XY plot: one candidate per cell over one or two axes, rendered on the test prompts) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: optimize', kind: 'template', required: true, help: 'What the model is told the optimize tool (runs the judge-scored optimizer over chosen dimensions, reads its leaderboard, stops it or applies its best) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: presets', kind: 'template', required: true, help: 'What the model is told the presets tool (lists, saves or applies saved weight maps) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: fork', kind: 'template', required: true, help: 'What the model is told the fork tool (loads a candidate recipe into the working recipe to build on it) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: import_recipe', kind: 'template', required: true, help: 'What the model is told the import_recipe tool (imports a recipe exported earlier, adding its sources from the library) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: export_candidate', kind: 'template', required: true, help: 'What the model is told the export_candidate tool (exports a candidate as recipe JSON and as a ComfyUI workflow) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: trace', kind: 'template', required: true, help: 'What the model is told the trace tool (draws a test picture again with the activation tracer on and waits for its trace) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: segment', kind: 'template', required: true, help: 'What the model is told the segment tool (finds a region of a test picture by a phrase (SAM 3) and keeps it as a mask) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: activations', kind: 'template', required: true, help: 'What the model is told the activations tool (reads which blocks and elements work for a traced picture, or inside a region of it) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: take_weights', kind: 'template', required: true, help: 'What the model is told the take_weights tool (turns a trace or a region into weights of the recipe: the blocks that make the look) does and when to use it.', values: MERGE_TOOL_VALUES },
      { name: 'Tool: fill_save_form', kind: 'template', required: true, help: 'What the model is told the fill_save_form tool (fills the Save form of a candidate for the user to check and save) does and when to use it.' },
      { name: 'Tool: scout_models', kind: 'template', required: true, help: 'What the model is told the scout_models tool (hands the model scout a task) does and when to use it.' },
      { name: 'Tool: scout_report', kind: 'template', required: true, help: 'What the model is told the scout_report tool (reads what the scout found) does and when to use it.' },
      { name: 'Tool: status', kind: 'template', required: true, help: 'What the model is told the status tool (sets the goal and checklist of the status card, or marks a step) does and when to use it.' },
    ],
  },
}
