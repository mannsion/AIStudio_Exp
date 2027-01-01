import type { AgentDocSpec } from '~/lib/agent-docs/catalog'
import { SCRATCH_TOOLS, WRITER, WRITER_TOOLS } from './targets'

/** `{{open}}Name{{close}}`: a reference picture's tag written in a doc (the template would read `{{Name}}` as a value). */
const BRACES = { open: 'writes the two opening braces', close: 'writes the two closing braces' }

/** What Bit's Instructions and State may use on Scratch (server/agent/profile.ts fills them in). */
const BIT_VALUES = {
  h3test: 'on in an H3Test session (one video, its MiniMax H3 prompt written by Bit, rendered by the user); empty on a Scratch string',
  prompt: 'H3Test only: every video of the test with its MiniMax H3 prompt as its prompt box holds it, the active one marked "(active)"',
  session_name: 'the session name',
  canvas: 'the clip canvas in pixels ("1344×768")',
  length: 'the length a new row starts with, in seconds with its frame count ("8 s (196 frames)")',
  max_seconds: 'the longest length a row may run, in seconds with its frame count ("13.67 s (328 frames)"): what the video engine\'s card runs well; longer clips get much slower',
  rows: 'the string, one row per line: its number, length, how it opens (a row that opens a scene — row 1 or a NEW SCENE — on its start picture with the words it was drawn from, or "no start picture yet" with what Bit does about it; a later row on the row above with or without its sound), its inputs (start picture, end picture, guides, reference pictures with their {{names}}, videos, audio clips, audio cue, control), the seed, how much of its words are written, and its takes with their state, progress, length and the chosen one; empty when the string has no rows',
  pictures: 'the session\'s bin, one item per line, numbered, with where rows use it: "#3 June walking (picture)", with their state while they are being made or failed and what each shows as far as the session knows (the words it was drawn from, or the edit that made it); empty when there are none',
  cast: 'the string\'s voices, one per line: "S1 June: a woman in her thirties, low warm voice…" (id, the name the shots use, the voice sentence); empty before the first voice is cast',
  script: 'the Writer\'s script in one line: its version, the concept it answers, its logline, how many rows are planned and written (with the call that hands the rest back) and whether it is laid out on the rows yet; empty before the first script',
  picture_engine: 'the picture setup scenes open on (/config › Pictures): its engine and model by name and what a scene opens on ("Pictures: SDXL · Nova Anime XL; every scene opens on a picture drawn with it"), or why it cannot draw and what to do',
  stitched: 'the latest stitched video of the string ("#7 Stitched string (video)"); empty before the first stitch',
  work: 'what runs right now (takes and pictures with their row and stage, step and time left), or empty when everything is idle',
  ...BRACES,
  rules: 'the user\'s rules for this session (/rules), one per line; empty when none',
  problems: 'what keeps a row from rendering, one per line with its row number (empty when every row can render)',
  warnings: 'what may make a row come out worse though it renders (lines over its speech budget, spoken words in quotes, lines over an empty soundscape), one per line with its row number; empty when there is nothing',
}

type Section = AgentDocSpec['sections'][number]
const tool = (name: string, help: string): Section => ({ name: `Tool: ${name}`, kind: 'template', required: true, help, values: BRACES })

const SCRATCH_HELP: Record<string, string> = {
  read_scratch: 'the whole string as numbers and names: every row (length, how it opens, its words in short, its takes, problems), the pictures and the stitched video; one row in full with the prompt it would send',
  add_row: 'add a row to the string (after a row, else at the end) with its first words and the seconds its beat needs',
  write_prompt: 'H3Test: write the MiniMax H3 prompt into the prompt box, whole, as H3 reads it',
  write_section: 'H3Test: rewrite one section of a video\'s prompt, the others kept',
  set_line: 'H3Test: write one spoken line in MiniMax\'s exact form, replacing line N or after sentence N of the shot',
  remove_line: 'H3Test: take one spoken line out of a video\'s prompt',
  new_video: 'H3Test: a new video continuing another (its references and inputs, its active output\'s last frame as the start), made active',
  open_video: 'H3Test: make another video the active one',
  write_row: 'write a row\'s beat, ends, seconds, style, shot, soundscape, music, summary, style embeddings or raw prompt',
  cut_to: 'cut to a later shot inside a row at a time',
  uncut: 'remove a later shot of a row',
  set_speaker: 'cast a voice for the whole string: its id (S1, S2…), the name the shots use, how it sounds and the age stated for the person',
  say: 'add a spoken line to a row: the cast voice that says it, what they do as they say it, the words, the shot',
  unsay: 'remove a spoken line of a row',
  set_row: 'a row\'s own length (seconds), its seed, whether it carries the row above\'s sound, whether the row above\'s reference pictures and audio carry into it (carry_references, on by default) and whether it opens a new scene (new_scene: continues nothing, its own start picture, a cut)',
  move_row: 'move a row to another place in the string',
  remove_row: 'remove a row',
  set_length: 'change the length new rows start with (rows that ran the old one move with it; rows with their own keep it)',
  make_picture: 'draw the opening picture of a row that opens a scene (row 1, a new scene) with the session\'s picture setup and put it on the row',
  use_picture: 'use a picture from the bin as the opening picture of a row that opens a scene',
  place: 'put a bin item into a row: start or end picture, a guide at a time, a reference picture with its name, a reference video or audio clip, the audio cue, a control video or its mask',
  unplace: 'take an input out of a row',
  move_guide: 'move a guide picture to another time in its row',
  render_row: 'queue takes of a row',
  choose_take: 'choose the take a row uses in the string and as the next row\'s start',
  stitch: 'join every row\'s chosen take into one video',
  wait: 'wait for running takes and pictures and report their progress',
  cancel: 'stop a take, a row\'s takes or every take',
  delete_takes: 'delete a take, a row\'s takes, or every take made at another length than its row runs',
  start_auto: 'switch Auto on after laying out the shots: the page then drives Bit row by row until the user switches it off',
  redo_from: 'H3Test: replan from one video down (to `to`): each rendered again in order, its prompt written again with the user\'s feedback; finished videos above stay',
  stop_auto: 'H3Test: switch Auto off; a render under way finishes',
  run_status: 'H3Test: the Auto run: on or paused and why, its goal and beats, what each video still owes, what is under way',
  use_reference: 'H3Test: put a bin picture on a video as a reference picture (replace clears its others)',
  apply_script: 'lay the Writer\'s script out on the rows: the cast, each row\'s words, beat and ends; rows added or removed to fit; nothing renders',
}

/** What the Writer's instructions may use (server/agent/writer.ts fills them in). */
const WRITER_VALUES = { rows_max: 'the most rows a script holds', batch: 'the most rows one write_rows call writes', ...BRACES }
const WRITER_HELP: Record<string, string> = {
  read_string: 'the string as it is: the concept and this turn\'s request, the size asked (read in code), every row (made or not, its seconds, beat, ends, where its take really ends, its inputs; shots and lines for rows with takes), the cast with ages and what they wear, the lengths and speech budget, the rules, the plan with each row written or not, its seconds, a new scene and what everyone wears as it opens, and the next call; rows="3-5" gives those rows in full',
  plan_script: 'plan the whole story: the logline, style, cast (with age and what each wears when the story starts) and one beat sentence per row, every row in order, rows of the string kept as they are, the rows that open a new scene; it is checked (the size asked, no beat twice, the cast) and sent back with what to fix, or kept',
  write_rows: 'write planned rows in full from row `from` on, a few a call, in order (beat, cause, a new scene, opens, ends, who is seen, events, the changes of clothes, sound, seconds); checked and sent back with what to fix, or kept; it answers what is left and the next call',
}

const toolSections = (names: readonly string[], help: Record<string, string>): Section[] =>
  names.map((name) => tool(name, `What the model is told the ${name} tool (${help[name] ?? name}) does and when to use it.`))

/** Video › Scratch's agent documents (src/lib/agent-docs/specs.ts explains the contracts). */
export const scratchAgentDocs: Record<string, AgentDocSpec> = {
  'profiles/video-scratch': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who Bit is on Scratch and how it answers: the words that stay the same every turn (the values still work here, but what changes each turn belongs in State).', values: BIT_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What Bit is told about the session each turn, sent with the request; the app fills in the values.', values: BIT_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ],
  },
  'toolsets/video-writer': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'The script writer\'s system prompt: how it plans a whole string\'s story for MiniMax H3 (every moment asked for, one new beat per row caused by the one before) and then writes the rows a few at a time (where each row opens and ends, who is seen, events in playback order with the lines in the cast\'s voices inside each row\'s speech budget, the sound) until every row is written.', values: WRITER_VALUES },
      ...WRITER_TOOLS.map((name): Section => ({ name: `Tool: ${name}`, kind: 'template', required: true, help: `What the Writer is told the ${name} tool (${WRITER_HELP[name]}) does.`, values: name === 'write_rows' ? { batch: WRITER_VALUES.batch, ...BRACES } : BRACES })),
      { name: `Tool: ${WRITER.start}`, kind: 'template', required: true, help: 'What Bit is told the write_script tool (handing the Writer the user\'s request to write or revise the script, waiting for it) does and when to use it.', values: BRACES },
      { name: `Tool: ${WRITER.report}`, kind: 'template', required: true, help: 'What Bit is told the script_report tool does.', values: BRACES },
      { name: 'Waiting', kind: 'template', required: false, help: 'What Bit is told when he answers while the Writer still works on a task (once per task); Conductor fills in the task.', values: { task: 'what the Writer was asked' } },
      { name: 'Finished', kind: 'template', required: false, help: 'What Bit is told before his next step when a Writer task has ended and he has not read the report yet; Conductor fills in the task and the report.', values: { task: 'what the Writer was asked', report: 'its report, or why it failed' } },
      { name: 'No report', kind: 'template', required: false, help: 'What the Writer is told when it stops without writing a report (once per task), so Bit still gets one.', values: {} },
    ],
  },
  'toolsets/video-scratch': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'How Bit works a Scratch string: rows of MiniMax H3 videos, each continuing the one above; the words of each row by MiniMax\'s prompt guide; the first picture; takes, choosing and the stitch. Joins the agent\'s own instructions.', values: BRACES },
      {
        name: 'Pictures', kind: 'template', required: true,
        help: 'On a Scratch string, after Instructions: the picture engine the scenes open on (the session\'s /config › Pictures) and how to prompt it, filled in from the shared engine guide; or why the setup cannot draw.',
        values: {
          ...BRACES, guide: 'the engine guide of the session\'s picture setup (engines/guide › Generation: engine and model, prompt rules, quality and negative words, example, LoRAs with their trigger words, sizes, the model\'s page); empty when it cannot draw',
          problem: 'why the picture setup cannot draw (a model not installed…), empty when it can', opening_words: 'on when the session opens scenes on words (/config), empty when on a picture',
          size: 'the size a picture of the clip\'s shape is drawn at ("2688×1536"), empty when not known',
        },
      },
      { name: 'H3 guide', kind: 'template', required: true, help: 'What Bit knows about MiniMax H3 in an H3Test (after its H3Test section): what the model does well and poorly, and why prompts and inputs fail, from MiniMax\'s guides, ComfyUI\'s docs and the issue trackers.', values: BRACES },
      { name: 'H3Test', kind: 'template', required: true, help: 'How Bit works an H3Test (in place of Instructions there): one video and one prompt, no rows or shots; read_scratch gives the prompt, write_prompt writes it; the user renders.', values: BRACES },
      ...toolSections(SCRATCH_TOOLS, SCRATCH_HELP),
      // the script writer's tools and Bit's two for it are offered by this toolset; their words live in Tools › Script writer
      ...[...WRITER_TOOLS, WRITER.start, WRITER.report].map((name): Section => ({ name: `Tool: ${name}`, kind: 'template', required: false, help: 'The script writer\'s: its words live in Tools › Script writer (toolsets/video-writer).' })),
    ],
  },
}
