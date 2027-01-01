import * as v from 'valibot'
import type { AgentToolResult } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { currentAgentTurn } from '~/server/agents/turn-context'
import type { DriveScope, ScriptsChange } from '../../contracts/types'
import { askedFrom, askedWords } from '../../domain/outline'
import { driveLine, driveNext, driveNote, endlessAsked } from '../../domain/drive'
import { scriptsBackend } from '../context'
import { sceneNamed, shotNamed } from './handles'
import { BRACES, kit, markDriveStarted } from './kit'

/**
 * The drive toolset (agent doc toolsets/video-scripts-drive; always on): Bit takes the script toward a goal the user gave in words
 * (`drive`), says where it stands (`drive_status`) and hands it back (`hand_over`). A drive runs in code (server/driver.ts): it makes
 * the drawings, frames, takes and the film itself; the pending note gives Bit only the steps that are his (`domain/drive.ts`).
 */

/** What the user may ask a drive to reach; "frames" is made with the drawings. */
const UNTIL = ['story', 'world', 'drawings', 'frames', 'takes', 'film'] as const
const SCOPE_WORDS: Record<DriveScope, string> = { story: 'the story', world: 'the World', drawings: 'the drawings and frames', takes: 'the takes and the film' }
const scopeOf = (until: (typeof UNTIL)[number]): DriveScope => until === 'frames' ? 'drawings' : until === 'film' ? 'takes' : until

export function registerDrive(context: ToolsetContext) {
  const { tool, record, load, apply, backend, schema } = kit(context, 'video-scripts-drive')
  const running = (id: string) => backend().jobs.running(id)

  tool({
    name: 'drive', input: v.strictObject({ goal: schema.reqText, until: v.optional(v.picklist(UNTIL)), scenes: schema.refs, shots: schema.refs, keep_going: v.optional(v.boolean()) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'drive(goal="Write and make the diner story", until="takes")'
      const { session, items, adultContent } = await load()
      // the film by default: the takes stitched into one video; "takes" stops before it
      const until = scopeOf(data.until ?? 'film')
      const noFilm = data.until === 'takes'
      const scenes = data.scenes?.length ? data.scenes.map((ref) => sceneNamed(session, ref, example).scene.id) : null
      // shots asked for by number before the script has any ("make shot 1" of a story still to be written) are kept as numbers
      const byNumber = !session.shots.length && !!data.shots?.length && data.shots.every((ref) => /^\s*\d+\s*$/.test(String(ref)))
      const shotNumbers = byNumber ? data.shots!.map((ref) => Number(String(ref).trim())) : null
      const shots = data.shots?.length && !byNumber ? data.shots.map((ref) => shotNamed(session, ref, example).shot.id) : null
      // a whole script keeps going scene after scene only when the user's own words ask for it and never say stop
      const asked = endlessAsked([data.goal, context.request])
      const endless = data.keep_going === true && asked && !scenes && !shots && !shotNumbers && until === 'takes'
      const notEndless = data.keep_going === true && !endless ? 'The drive is not endless: the request does not ask to keep going, or says to stop.' : null
      markDriveStarted(context)
      // the size the user asked for, read in code from their own words, kept for every later turn of the drive
      const sized = askedFrom([context.request, data.goal], session.memory?.asked)
      const remember: ScriptsChange[] = sized && JSON.stringify(sized) !== JSON.stringify(session.memory?.asked ?? null)
        ? [{ type: 'memory', memory: { plan: session.memory?.plan ?? [], notes: session.memory?.notes ?? [], ...session.memory?.outline ? { outline: session.memory.outline } : {}, asked: sized } }]
        : []
      const next = await apply([...remember, { type: 'drive.start', drive: { goal: data.goal.slice(0, 2000), until, scenes, shots, ...(shotNumbers ? { shotNumbers } : {}), endless, ...noFilm ? { noFilm } : {} } }], example)
      const step = driveNext(next, items, running, { adult: adultContent === true })
      const askedLine = askedWords(sized)
      record('drive', 'Took the script', `as far as ${SCOPE_WORDS[until]}${endless ? ', and on' : ''}`)
      return {
        output: {
          ok: true, driving: true, brief: `The drive runs now, as far as ${SCOPE_WORDS[until]}${endless ? ' and then scene after scene' : ''}: it makes the drawings, takes and film itself and asks you for the story when it needs it.`,
          next: driveLine(step), ...askedLine ? { asked: `The user asked for ${askedLine}: plan and write all of it.` } : {}, ...notEndless ? { note: notEndless } : {},
        },
      }
    },
  })

  tool({
    name: 'drive_status', input: v.strictObject({}),
    run: async (): Promise<AgentToolResult> => {
      const { session, items, adultContent } = await load()
      const drive = session.drive
      if (!drive) return { output: { ok: true, driving: false, brief: 'The user drives: nothing is asked of you until they say.' } }
      if (drive.halted) return { output: { ok: true, driving: true, done: false, halted: drive.halted, brief: 'The drive is halted: tell the user what failed, then hand_over.' } }
      const step = driveNext(session, items, running, { adult: adultContent === true })
      return {
        output: {
          ok: true, driving: true, done: step === null, goal: drive.goal, as_far_as: SCOPE_WORDS[drive.until], ...drive.endless ? { keeps_going: true } : {},
          next: driveLine(step),
        },
      }
    },
  })

  tool({
    name: 'hand_over', input: v.strictObject({ note: schema.text }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { session } = await load()
      if (!session.drive) return { output: { ok: true, brief: 'The user already drives.' } }
      await apply([{ type: 'drive.clear' }], 'hand_over(note="what was made and what is next")')
      record('drive', 'Handed the script back', data.note ? data.note.slice(0, 80) : null)
      return { output: { ok: true, brief: 'The user drives again: reply with what you made and what is next for them.' } }
    },
  })
}

/** The drive's pending note (Conductor's note when the model stops with work left): the next step and its call while it is Bit's. */
async function pending(context: ToolsetContext): Promise<string | null> {
  const { service, jobs } = scriptsBackend(context.services)
  const view = await service.view(context.subject.id)
  return view?.session.drive ? driveNote(view.session, view.items, (id) => jobs.running(id), { adult: view.adultContent === true }) : null
}

/** Turn ended by a stop (Stop, or the user takes the wheel): the drive is handed back to the user. */
async function finish(context: ToolsetContext): Promise<void> {
  if (!context.signal.aborted) return
  const { service } = scriptsBackend(context.services)
  const view = await service.view(context.subject.id).catch(() => null)
  if (!view?.session.drive) return
  await service.change(context.subject.id, { type: 'drive.clear' }, { by: 'agent', turn: currentAgentTurn() }).catch(() => {})
}

/** The drive toolset: its tools, its Instructions (how to make a whole script), the pending note and the hand-back on a stop. */
export const driveToolset: Toolset = {
  id: 'video-scripts-drive',
  register: registerDrive,
  instructions: (context) => context.docs.render('toolsets/video-scripts-drive', 'Instructions', BRACES),
  pending,
  finish,
}
