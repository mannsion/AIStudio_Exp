import type { AgentDocSpec } from '~/lib/agent-docs/catalog'

/**
 * What Bit's Instructions and State may use in Characters (server/agent/profile.ts fills them in from server/agent/words.ts): the whole
 * library, where the user is, and, for the character in front, its own record. The character's values are empty when none is in front.
 */
const CHARACTER_VALUES = {
  count: 'how many characters the workspace has',
  characters: 'the workspace\'s characters, newest change first, one per line: name, how many of the ten stages are done, and the stages that work, wait, stopped on an error or are out of date, with "in front" on the character in front; empty when there are none',
  engines: 'the image engines the design can be drawn on, one per line: id and name',
  page: 'where the user is: the Characters page, or a character\'s studio with that character selected and the stage open there',
  busy: 'what works now in any character, one per line: the character, the stage, its step and progress, and the stages waiting behind it; empty when nothing runs',
  front: 'the name of the character in front (the studio the user has open, else the one made or spoken of last), empty when none is',
  front_open: 'set when the character in front is the one whose studio the user has open',
  name: "the character's name",
  description: "the brief's description in the user's words, empty before it is written",
  style: "the brief's style words (anime, realistic, clay…), empty when none",
  height: 'the standing height in centimetres the sculpt is scaled to',
  engine: 'the image engine the design is drawn on, empty for the workspace\'s default',
  stages: 'the ten stages in order, one per line: name, state (not made yet, waiting, working, done, out of date, failed), runs, and the picked run\'s key numbers and the checks that missed',
  working: 'what runs now: the stage, its step, the step\'s progress and note, and the stages waiting behind it; empty when nothing runs',
  out_of_date: 'the stages whose picked run was made from an earlier pick of a stage above, or in the old order of the stages (the skin before the muscle and fat), one per line with why; empty when none',
  failed: 'the checks that missed in the picked runs and the errors of each stage\'s newest run that an error stopped, one per line; empty when none',
}

const TOOL = (name: string, what: string) => ({ name: `Tool: ${name}`, kind: 'template' as const, required: true, help: `What the model is told the ${name} tool (${what}) does and when to use it.` })

/** Bit's documents in Characters (src/lib/agent-docs/specs.ts explains the contracts). */
export const charactersAgentDocs: Record<string, AgentDocSpec> = {
  'profiles/characters': {
    group: 'Agents',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: 'Who Bit is in Characters (one agent, one chat, on the Characters page and in every studio) and how he answers: the words that stay the same every turn (what changes each turn belongs in State).', values: CHARACTER_VALUES },
      { name: 'State', kind: 'template', required: false, help: 'What Bit is told each turn, sent with the request and refreshed at every step: the characters, where the user is, what works now and the character in front; the app fills in the values.', values: CHARACTER_VALUES },
      { name: 'Described in summaries as', kind: 'text', required: true, help: 'How the agent is named when older messages are summarized.' },
      { name: 'Summaries keep', kind: 'text', required: true, help: 'What a summary of older messages must keep.' },
    ],
  },
  'toolsets/characters': {
    group: 'Tools',
    sections: [
      { name: 'Instructions', kind: 'template', required: true, help: "How Bit uses these tools; joins the agent's own instructions.", values: { images: 'set when the model takes pictures (look returns the picture itself)', wait_seconds: 'the longest one wait call holds, in seconds' } },
      { ...TOOL('make_character', 'makes a new character from a name and a brief, and queues every stage and the motions asked for'), values: { stages: 'the stages a new character is made through, in order, id and name (the rig is the last)' } },
      TOOL('read_character', 'the brief, every stage with its state, the picked runs\' settings, numbers and checks, and the live step'),
      TOOL('set_brief', 'changes the description, style, height or image engine of the brief'),
      { ...TOOL('run_stage', 'queues a run of a stage with its settings by name, optionally through a later stage'), values: { settings: 'every stage\'s settings, one per line: stage, name, kind, default and range or choices' } },
      { ...TOOL('wait', 'waits until the character\'s work ends or its step changes'), values: { wait_seconds: 'the longest one wait call holds, in seconds' } },
      TOOL('stop', 'stops one run, or everything the character has waiting and working'),
      TOOL('pick_run', 'picks a finished run of a stage, the one the stages below read'),
      TOOL('look', 'a stage\'s picture: the design, the views or a view, the hair as the hair model drew it, or a grow stage\'s contact sheet (the motion\'s: the clip in eight frames)'),
      TOOL('runs', 'a stage\'s runs, with their settings, numbers, checks and errors'),
      TOOL('delete_run', 'deletes one run of a stage and its files'),
      { name: 'Pending', kind: 'template', required: true, help: 'The note Bit is given when he is about to end a turn while a character he made or started work on still has stages waiting or working.', values: { character: 'the character\'s name', work: 'what runs now in it and what waits behind' } },
    ],
  },
}
