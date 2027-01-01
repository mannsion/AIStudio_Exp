import { normalizeTags } from '../../domain/tags'
import * as v from 'valibot'
import { limitsWhy, secondsLabel } from '~/lib/video/h3-limits'
import { videoLimits } from '~/server/video/limits'
import { currentAgentTurn } from '~/server/agents/turn-context'
import { defineTool, errorText, once, useConfiguredTool, type AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { Actor, ScriptsChange, ScriptsSession, ScriptsView } from '../../contracts/types'
import { scriptsBackend } from '../context'
import { processSingleton } from '~/server/process-singleton'
import { angleOf, ANGLES, framingOf, FRAMINGS, heightOf, HEIGHTS, moveOf, MOVES, Teach } from './handles'
import { CONTENTS, COVERS, RAIN, SPACES, SURFACES, TEMPERATURE, WETNESS, WIND } from '../../domain/conditions'

/**
 * The tool kit every Scripts toolset file uses: the one service the page calls too (what Bit can do is what the user can), the
 * session, the actor a change is journalled under, the Teach wrapper that turns a mistake into `{ ok: false, error, fix }`, change
 * applying (a refusal from the domain becomes a Teach with its own sentence), a halted drive, and the schemas the tools share.
 * Every toolset reads its words from the agent docs `toolsets/<id>`; names in them are written with BRACES where braces show.
 */

/** `{{open}}Name{{close}}` in the agent docs: a name's braces (the template would read `{{Name}}` as a value). */
export const BRACES = { open: '{{', close: '}}' }

/**
 * A shot length the video engine's card runs well (a longer take gets much slower): clamped to 1 .. the longest, to a tenth, with a
 * note when it was cut down. Never throws.
 */
export async function withinCard(seconds: number | undefined): Promise<{ seconds: number | undefined; note: string | null }> {
  if (seconds === undefined) return { seconds, note: null }
  const limits = await videoLimits()
  const tenth = (value: number) => Math.round(value * 10) / 10
  const longest = tenth(limits.maxSeconds)
  if (seconds > limits.maxSeconds + 0.05) return { seconds: longest, note: `Shot seconds ${tenth(seconds)} is over the longest a shot runs here (${secondsLabel(limits.maxSeconds)}): set to ${longest}. ${limitsWhy(limits)} Move the actions that do not fit to the next shot.` }
  return { seconds: Math.max(1, tenth(seconds)), note: null }
}

/** A call's arguments as stable JSON (object keys sorted, however deep). */
const stable = (value: unknown): string => JSON.stringify(value, (_key, one) =>
  one && typeof one === 'object' && !Array.isArray(one) ? Object.fromEntries(Object.entries(one).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)) : one) ?? 'null'

/** Per turn (keyed on its context): how many times each call (tool name and arguments) has failed. */
const failures = new WeakMap<object, Map<string, number>>()

/** The tools Bit may still call while a drive is halted on something that broke: reading, looking, showing, waiting and handing over. */
const WHILE_HALTED: ReadonlySet<string> = new Set(['read_script', 'read_shot', 'show', 'queue', 'drive_status', 'hand_over'])

/** A JavaScript error is the app's own bug, never the agent's mistake: it halts a drive. */
const isBug = (error: unknown) => error instanceof TypeError || error instanceof ReferenceError || error instanceof RangeError || error instanceof SyntaxError

export function kit(context: ToolsetContext, toolset: string) {
  const sessionId = context.subject.id
  const backend = () => scriptsBackend(context.services)
  const service = () => backend().service
  const limits = context.policies.validation
  const describe = (name: string) => context.docs.render(`toolsets/${toolset}`, `Tool: ${name}`, BRACES)

  /** Who a change is journalled under: the agent, in this turn. */
  const actor = (): Actor => ({ by: 'agent', turn: currentAgentTurn() })

  const load = async (): Promise<ScriptsView> => {
    const view = await service().view(sessionId)
    if (!view) throw new Error('This script no longer exists.')
    return view
  }

  /** A tool that broke on the app's own bug while Bit drives: the drive halts on it, for the user to see. */
  const haltOnBug = async (name: string, error: unknown) => {
    const view = await service().view(sessionId).catch(() => null)
    if (!view?.session.drive || view.session.drive.halted) return
    await service().change(sessionId, { type: 'drive.halt', reason: `The ${name.replace(/_/g, ' ')} tool broke: ${errorText(error)}` }, actor()).catch(() => {})
  }

  /**
   * Registers a tool: idempotent per call, and a Teach (a mistake with its fix) becomes the result `{ ok: false, error, fix }`.
   * While a drive is halted on something that broke, only reading, waiting and handing over go on: every other call answers with
   * what broke, so nothing is retried or worked around.
   */
  const tool = <T extends v.GenericSchema>(definition: Omit<Parameters<typeof defineTool<T>>[0], 'description'>) => useConfiguredTool(context, toolset, defineTool<T>({
    ...definition, description: describe(definition.name),
    run: (call) => once(context, call.toolCallId, async (): Promise<AgentToolResult> => {
      if (!WHILE_HALTED.has(definition.name)) {
        const halted = (await service().view(sessionId).catch(() => null))?.session.drive?.halted
        if (halted) return { output: { ok: false, error: `The drive halted: ${halted}`, fix: 'Stop: tell the user what failed, in one sentence.' } }
      }
      const signature = `${definition.name} ${stable(call.data)}`
      /** A failed call, counted; the same one again says so. */
      const failed = (error: string, fix: string): AgentToolResult => {
        const seen = failures.get(context) ?? new Map<string, number>()
        failures.set(context, seen)
        const before = seen.get(signature) ?? 0
        seen.set(signature, before + 1)
        return { output: before ? { ok: false, error, fix, repeated: true, note: 'You sent this exact call before and it failed the same way: change what the error names, or do the next step instead.' } : { ok: false, error, fix } }
      }
      try { return await definition.run(call) } catch (error) {
        if (error instanceof Teach) return failed(error.message, error.fix)
        // the turn ending is not the tool's mistake; a refusal from the service (its own sentence) is, and reads as one
        if (context.signal.aborted) throw error
        if (isBug(error)) await haltOnBug(definition.name, error)
        return failed(errorText(error), 'read_script()')
      }
    }),
  }))

  /** One line of the turn's activity; its kind is the tool's name in kebab case (`write-script`), as activity kinds are written. */
  const record = (kind: string, label: string, detail: string | null = null, extra: { status?: 'done' | 'failed'; targetId?: string | null } = {}) =>
    context.record({ kind: kind.replace(/_/g, '-'), label, status: extra.status ?? 'done', detail, imageId: null, targetId: extra.targetId ?? sessionId })

  /** Applies changes as one batch; a refusal from the domain becomes a Teach with its sentence and the call to read again. Answers the session after. */
  const apply = async (changes: ScriptsChange[], example = 'read_script()'): Promise<ScriptsSession> => {
    if (!changes.length) return (await load()).session
    try { return changes.length === 1 ? await service().change(sessionId, changes[0]!, actor()) : await service().changes(sessionId, changes, actor()) } catch (error) {
      if (error instanceof Teach) throw error
      throw new Teach(errorText(error), example)
    }
  }

  const name = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars))
  const text = v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars))
  const ref = v.union([name, v.number()])
  // the camera's words in any common form ("eye level", "close-up", "dolly in"), each turned into its one value; words that are no
  // camera word at all (a description written in the wrong field) leave the camera as it was rather than refusing a whole script
  const word = <T extends string>(of: (text: string) => T | null, values: readonly T[], what: string, like: string) =>
    v.optional(v.pipe(v.string(), v.transform((text) => of(text) ?? undefined), v.optional(v.picklist(values, `${what} is one of ${values.join(', ')} (or words like ${like})`))))
  const camera = v.strictObject({
    angle: word(angleOf, ANGLES, 'angle', '"eye level", "straight down", "overhead", "from below"'), height: word(heightOf, HEIGHTS, 'height', '"eye level", "ground", "overhead"'),
    framing: word(framingOf, FRAMINGS, 'framing', '"close-up", "medium shot", "establishing"'), size: word(framingOf, FRAMINGS, 'size', '"close-up", "medium shot"'),
    move: word(moveOf, MOVES, 'move', '"dolly in", "pull back", "locked off"'), side: v.optional(name), subject: v.optional(name),
  })
  const prop = v.strictObject({ open: v.optional(v.boolean()), contents: v.optional(v.picklist(CONTENTS)), hot: v.optional(v.boolean()), spill: v.optional(v.boolean()) })
  const wetness = v.optional(v.picklist(WETNESS))
  const action = v.strictObject({
    subject: v.optional(name), verb: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80))), object: v.optional(name), to: v.optional(name),
    hand: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))), text: v.optional(text),
    /** an "other" action's explicit physical change: wetness, or a prop's state */
    changes: v.optional(v.strictObject({ wetness, prop: v.optional(prop) })),
  })
  const line = v.strictObject({ speaker: name, say: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars)), how: v.optional(text) })
  const conditions = v.strictObject({
    space: v.optional(v.picklist(SPACES)),
    weather: v.optional(v.strictObject({ rain: v.optional(v.picklist(RAIN)), wind: v.optional(v.picklist(WIND)), temperature: v.optional(v.picklist(TEMPERATURE)) })),
    cover: v.optional(v.picklist(COVERS)),
    surface: v.optional(v.picklist(SURFACES)),
    note: v.optional(text),
  })
  const start = v.strictObject({
    entity: name, zone: v.optional(name), on: v.optional(name), posture: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(60))), facing: v.optional(name),
    left: v.optional(name), right: v.optional(name), gaze: v.optional(name), expression: v.optional(text),
    /** the outfits they wear, by name (an empty list: bare) */
    wearing: v.optional(v.array(name)),
    /** dry, damp or soaked through; the weather and the scene's cover decide what is plausible */
    wetness,
    /** an object's physical state: open/closed, how full, hot, spilled */
    prop: v.optional(prop),
    /** in the scene but not seen: behind a door, on the phone, a voice over the shot (heard, never drawn) */
    offscreen: v.optional(v.boolean()),
  })
  // any number: below 1 becomes 1 and above 30 is 30 (a clamp, never a refusal); withinCard cuts it to the card later
  const seconds = v.pipe(v.number(), v.transform((value) => Math.min(30, Math.max(1, value))))

  const schema = {
    name: v.optional(name), reqName: name, text: v.optional(text), reqText: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars)),
    /** A scene, a shot…: its number, or its name. */
    ref, optRef: v.optional(ref), refs: v.optional(v.array(ref)),
    names: v.optional(v.array(name)),
    flag: v.optional(v.boolean()),
    /** Danbooru tags, one line of comma separated tags (stored cleaned). */
    tags: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars), v.transform(cleanTags))),
    /** A character's age in years, or null for not stated. */
    age: v.optional(v.nullable(v.pipe(v.number(), v.minValue(0), v.maxValue(150)))),
    seconds: v.optional(seconds),
    camera: v.optional(camera),
    events: v.array(v.union([action, line])),
    optEvents: v.optional(v.array(v.union([action, line]))),
    conditions, prop, wetness,
    start,
    /** Which look each present entity wears in a scene: `[{ entity, label }]`, or `{ "June": "Green coat" }`. */
    looks: v.optional(v.union([v.array(v.union([v.object({ entity: name, label: name }), v.tuple([name, name])])), v.record(v.string(), v.string())])),
  }

  return { sessionId, backend, service, limits, describe, tool, actor, record, load, apply, schema }
}

export type Kit = ReturnType<typeof kit>

/** Danbooru tags as one line: comma separated, trimmed, lowercased, without repeats, at most 60. */
/** A model's tags answer as booru tags (domain/tags.ts `normalizeTags`): a chat reply or a paragraph comes back empty, never a prompt. */
export const cleanTags = normalizeTags

/** The looks of a scene as pairs, whichever way the call wrote them. */
export const lookPairs = (looks: readonly ({ entity: string; label: string } | readonly [string, string])[] | Record<string, string> | undefined): { entity: string; label: string }[] =>
  !looks ? [] : Array.isArray(looks) ? looks.map((one) => Array.isArray(one) ? { entity: one[0], label: one[1] } : one as { entity: string; label: string }) : Object.entries(looks).map(([entity, label]) => ({ entity, label }))

/** The turns (by their request) in which Bit started a drive: from then on the drive makes the pictures and takes, not he. */
const drivenTurns = processSingleton('scripts.drivenTurns', () => new Set<string>())

/** Marks this turn as one that started a drive. */
export function markDriveStarted(context: Pick<ToolsetContext, 'messageId'>): void {
  drivenTurns.add(context.messageId)
  // the set holds the last turns only
  if (drivenTurns.size > 200) drivenTurns.delete(drivenTurns.values().next().value!)
}

/**
 * The answer of a making tool in a turn that started the drive: nothing is queued, since the drive makes it (two makers drew the
 * same base twice). Null when this turn did not start a drive (a turn the driver began for a fix keeps its tools).
 */
export function drivenAnswer(context: Pick<ToolsetContext, 'messageId'>): AgentToolResult | null {
  return drivenTurns.has(context.messageId) ? { output: { ok: true, queued: 0, note: 'The drive makes this: nothing queued. End your turn; it goes on by itself.' } } : null
}
