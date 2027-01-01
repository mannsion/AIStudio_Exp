import type { AgentDocSpec } from '~/lib/agent-docs/catalog'
import { SCRIPTS_AGENT, SCRIPTS_TOOLS, type ScriptsToolset } from './targets'

/**
 * Video › Scripts' agent documents (src/lib/agent-docs/specs.ts explains the contracts): Bit's profile and one toolset doc per
 * toolset of `SCRIPTS_TOOLS`. Every word the agent reads is in these docs; server/agent/ supplies only the values.
 */

/** What Bit's Instructions and State may use (server/agent/profile.ts fills them in). */
export const SCRIPTS_PROFILE_VALUES: Record<string, string> = {
  session_name: 'the session name',
  adult: 'a flag: set while the workspace allows adult content (its NSFW setting is on), empty while it does not',
  adult_loras: 'while adult content is on, the adult LoRAs set: for pictures of anyone bare, each character\'s own, and for takes; empty when none is set',
  focus: 'where the user is on the page right now: the view, what is selected there and the page\'s own line about it ("You are in Shots. Selected: shot 3 …"), or that nothing is selected; the first thing the State says',
  flow: 'how the shots are made: continuous (every shot after a scene\'s first carries on from the take before it; a cut is a shot set fresh) or each shot from its own scene drawing',
  engines: 'the engine, model and LoRA count the script draws, edits and draws bare references with, then the entities with engines of their own; one line per job',
  draw_setup: 'the drawing job: engine · model · LoRAs the first drawings (a front, a place\'s wide plate) are made with',
  bare_setup: 'while adult content is on: engine · model · LoRAs a character\'s bare front is made with; empty while it is off',
  canvas: 'the session canvas in pixels ("1216×704")',
  take_preset: 'the preset takes render at, its steps and about how long a take runs ("Draft: 8 steps, about a minute a take")',
  max_seconds: 'the longest a shot may run, in seconds with its frame count ("13.7 s (328 frames)"): what the video engine\'s card runs well; longer takes get much slower',
  logline: 'the story\'s logline, its style and its premise; empty when none is written',
  medium: 'the script\'s medium, how every picture is rendered ("realistic photograph"); empty while none is set (then nothing can be drawn)',
  plan: 'Bit\'s own plan for the script, one step per line: "1. [done] …", the first open step "2. [next] …", the rest "3. [ ] …"; empty when he has no plan',
  notes: 'Bit\'s own notes about the script, one per line ("1. …"); empty when he has none',
  outline: 'the outline of the whole story the user asked for, one scene per line: "1. [written] The door: …", "2. [to write] …"; empty when there is none',
  asked: 'the size the user asked for, read in code from their words: "8 scenes, about 3 minutes"; empty when they stated none',
  world: 'the World in full: a heading per kind, then one line per entity: a character\'s age, card, voice and which views are drawn; an outfit\'s, object\'s or place\'s card, a place\'s zones; out-of-date drawings marked; empty when the World is empty',
  scenes: 'every scene in full: its head with place, time, physical conditions (space, weather, cover, ground), who is present and its soundscape ("[no soundscape]" while none); "Starts:" with where everyone is and what they wear and hold; one line per shot with its length, camera, status (blocked, ready, rendering, chosen, stale), marks ("[no sound]", "[take unchecked]", "[take failed its check: …]", likewise frame), its events and lines in order and what is heard, its rule problems with their fixes under it; "Ends:" with where everyone is at the scene\'s end; the earliest scenes of a long script are shortened to their heads, shot lines and Ends; empty when there are no scenes',
  voices: 'each character\'s name and voice, one per line, "(no voice)" when none is written; empty when there are no characters',
  unchecked: 'while the script checks its work: the shots whose chosen take or first frame has no verdict from Bit yet (he has not looked at it with look and judged it with judge), one per line; empty when every one has or checks are off',
  work: 'what is drawing or rendering right now, one per line, or empty when everything is idle',
  driving: 'while a drive runs (in code, making the drawings, takes and film itself): how far it goes, whether it keeps going scene after scene, and the user\'s own words; empty while the user drives',
  checks: 'a flag: set while the script checks its work (every scene drawing and take looked at and judged, bad ones remade, only passed takes in the film), empty while it does not (nothing is judged)',
  draw_tags: 'a flag: set when the drawing job\'s prompt style is tags (SDXL Illustrious, NoobAI, Pony), so every entity and look needs Danbooru tags; empty otherwise',
  drive_next: 'while a drive runs: what it does now, and when the step is Bit\'s (the story, a fix) the call that does it; HALTED with the reason when it stopped; empty while the user drives',
}

type Section = AgentDocSpec['sections'][number]
const tool = (name: string, help: string): Section => ({ name: `Tool: ${name}`, kind: 'template', required: true, help, values: {} })
const instructions = (help: string): Section => ({ name: 'Instructions', kind: 'template', required: true, help: `${help} Joins the agent's own instructions.`, values: {} })

/** One phrase for what each tool does, for the editor's help on its `Tool:` section. */
const TOOL_HELP: Record<string, string> = {
  read_script: 'the script as scenes and shots, or one scene in full',
  read_shot: 'one shot in full: its events, the start and end state, its inputs, the prompt, its takes and the verdicts on its chosen take and first frame',
  look: 'see a shot\'s chosen take (its first, middle and last frames) or first frame, or any drawing, frame or take, with who should be in it and what to check',
  set_flow: 'make the script continuous (each shot carries on from the take before it) or one scene drawing per shot. Example: set_flow(flow="continuous")',
  show: 'ask the page to open a view, a shot or an entity',
  queue: 'see the drawings and takes that run or wait, or stop them',
  plan: 'write your own plan for the script as steps in order, add steps, tick them off as done; shown in your State every step',
  note: 'keep a fact or decision about the script (who is who, an arrangement, what the user asked for); your notes are shown in your State every step',
  set_story: 'change the logline, premise or style',
  add_scene: 'add a scene with its place, time, prose, soundscape (sound), who is present and how each starts, and optionally its first shots',
  set_scene: 'change or move a scene, or write its soundscape (sound)',
  set_conditions: 'set a scene\'s physical facts: space, rain, wind, temperature, cover and ground, so the shots keep the weather straight',
  set_prop: 'set how an object or person physically is at the start of a scene: wetness, an umbrella open or closed, a cup full, half or empty and hot or cold, spilled',
  remove_scene: 'remove a scene',
  add_entity: 'add one or several characters, outfits, objects and places to the World (a name it has already is updated)',
  set_entity: 'change an entity\'s name, card, voice or a character\'s age',
  remove_entity: 'remove an entity from the World',
  add_appearance: 'add an outfit or state to an entity',
  set_appearance: 'change an appearance',
  add_zone: 'add a named zone to a place',
  add_shot: 'add one shot or several in order (`shots`) to a scene, with its sound: what is heard during the shot, close and in order; H3 makes every sound from the words. Example: add_shot(scene=1, seconds=5, sound="A chair scrapes, then June exhales slowly.", events=[...])',
  set_shot: 'change a shot\'s name, length, camera, continuation (or a fresh start in a continuous script), sound (what is heard during the shot, close and in order; H3 makes every sound from the words) or LoRAs. Example: set_shot(shot=2, sound="Cup on saucer, a soft sip, the diner hum.")',
  set_events: 'replace a shot\'s events and lines, or add to them (append)',
  remove_shot: 'remove a shot, or fold it into the shot before (merge)',
  set_start: 'set how a scene starts: where each entity is, what it does, wears, whether it is dry, damp or soaked, and an object\'s physical state (someone not in the scene joins it)',
  draw: 'draw an entity\'s appearance in one view (a character\'s other pictures are edits of its front; redraw=true makes the front again); an optional caption replaces the app\'s template prompt for the front and must still name everyone and every reference picture the way the engine guide says',
  edit_drawing: 'change a drawing with an instruction',
  compose_frame: 'compose a shot\'s first or last frame from the place and the drawings; an optional caption is the frame\'s whole prompt, replacing the app\'s template, and must still name everyone and every reference picture the way the engine guide says',
  draw_sheet: 'draw every view of an entity at once: its whole clean reference sheet; an optional caption replaces the app\'s template prompt for the front (the turned views keep the app\'s turn instruction) and must still name everyone and every reference picture the way the engine guide says',
  judge: 'only while the script checks its work: record your verdict on a take or scene drawing after look; a passed take also gets ends: how it ends (who is where, lying or sitting, facing which way, holding what), the words the next shot opens on. Example: judge(shot=3, what="take", ok=true, ends="Theo lies on his back; Mara sits astride his hips facing him, hands on his chest")',
  render: 'queue one new take per shot',
  discard_takes: 'throw out takes that no longer fit the script',
  finish_take: 'finish a take on the user\'s ask: 48 or 60 fps, upscale, fix its sound or refine its faces',
  stitch_film: 'stitch every shot\'s chosen take, in story order, into one film to watch',
  loras: 'list the installed picture LoRAs (the edit engine\'s, or another image engine\'s with engine) and video LoRAs a shot or a job can use',
  adult_loras: 'set the LoRAs every picture and take showing anyone bare runs with (only while the workspace allows adult content)',
  set_engines: 'choose the engine, model and LoRAs for drawing, editing or bare references, for the script or for one entity. Examples: set_engines(job="bare", engine="krea2", model="LUSTIFY"); set_engines(entity="Lena", job="edit", engine="qwen-image", loras=["NSFW LORA | Qwen Image 2.1"]); job="video" sets the script\'s video quality: set_engines(job="video", preset="final", frames_model="PinkCherry", references_model="10eros", loras=[{name:"HMNSFW", strength:0.9}]) (preset by id or label, the FL2VA and Ref2VA checkpoints by title or file name, "default" clears one)',
  scout_models: 'search the model stores for LoRAs and models to install',
  install_model: 'download one model into the model library',
  drive: 'start the drive toward a goal the user gave in words: the code makes the drawings, takes and film, and asks Bit for the story; keep_going carries a whole script on scene after scene',
  drive_status: 'whether a drive runs, as far as, and what it does now (with the call when the step is Bit\'s)',
  hand_over: 'give the script back to the user with one note of what was made and what is next',
}

const INSTRUCTIONS: Record<ScriptsToolset, string> = {
  'video-scripts-core': 'How Bit reads the script and one shot, asks the page to show something and looks at the work that runs.',
  'video-scripts-story': 'How Bit plans the script and writes it one piece at a time: his plan and notes, the logline, premise and style, and each scene.',
  'video-scripts-world': 'How Bit keeps the World: characters, objects and places, their appearances and a place\'s zones.',
  'video-scripts-shots': 'How Bit builds a scene\'s shots: events and lines in order, camera, length and the start state of a scene.',
  'video-scripts-make': 'How Bit makes drawings, frames and takes, finishes a take when asked, and what stays the user\'s call.',
  'video-scripts-drive': 'How Bit drives the script toward a goal, says where it is and hands it back.',
}

const TAGS_REQUEST_VALUES: Record<string, string> = {
  kind: 'what is drawn: character, outfit, object or place',
  name: 'the entity\'s exact name',
  card: 'its card, the description in the user\'s words',
  look: 'the look (appearance) being drawn: its label and description; empty for the first, plain one',
  adult: 'a flag: set while the workspace allows adult content, empty while it does not',
  style: 'the script\'s style (medium, light, colour); empty when none is written',
}

const toolsetDoc = (id: ScriptsToolset): AgentDocSpec => ({
  group: 'Tools',
  sections: [
    id === 'video-scripts-make'
      ? { ...instructions(INSTRUCTIONS[id]), values: { generation: "the edit engine's guide (Engines › Guide), filled in: rules, model page, LoRA pages, sizes" } }
      : instructions(INSTRUCTIONS[id]),
    ...SCRIPTS_TOOLS[id].map((name) => tool(name, `What the model is told the ${name} tool (${TOOL_HELP[name] ?? name}) does and when to use it.`)),
    ...id === 'video-scripts-make' ? [{ name: 'Tags request', kind: 'template' as const, required: true, help: 'The one-off question that asks the model for the Danbooru tags of one entity\'s reference drawing, for tag-prompted drawing engines.', values: TAGS_REQUEST_VALUES }] : [],
  ],
})

/** Video › Scripts' agent documents. */
export const scriptsAgentDocs: Record<string, AgentDocSpec> = {
  [`profiles/${SCRIPTS_AGENT}`]: {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who the Scripts assistant is and how it works: the words that stay the same every turn (the values still work here, but what changes each turn belongs in State).', values: SCRIPTS_PROFILE_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What the agent is told about the session each turn, sent with the request: where the user is first, then the script; the app fills in the values.', values: SCRIPTS_PROFILE_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ],
  },
  ...Object.fromEntries((Object.keys(SCRIPTS_TOOLS) as ScriptsToolset[]).map((id) => [`toolsets/${id}`, toolsetDoc(id)])),
}
