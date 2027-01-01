import * as v from 'valibot'
import { errorText, type AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { TOOLSETS } from '../../contracts/targets'
import type { MediaKind } from '../../contracts/types'
import { rowRoleProblem } from '../../domain/row-place'
import { opensScene } from '../../domain/rows'
import { mediaNamed, mediaWord, rowInputs, rowNumbered, Teach } from './handles'
import { helpers } from './tools'

/**
 * Bit's tools for what each row is made from (agent doc toolsets/video-scratch): placing bin items into a row's inputs (row 1's start
 * picture, an end picture, guides, reference pictures, videos and audio clips, the audio cue, the control) or taking them out. Any
 * reference makes the row render on the reference model, where the start and end pictures are pinned. The page's drops call the same
 * service functions.
 */

const ROLES = ['first', 'last', 'guide', 'picture', 'video', 'audio', 'audio_at', 'control', 'mask'] as const
type Role = (typeof ROLES)[number]
const KIND: Record<Role, MediaKind> = { first: 'picture', last: 'picture', guide: 'picture', picture: 'picture', video: 'video', audio: 'audio', audio_at: 'audio', control: 'video', mask: 'video' }
const LISTS: readonly Role[] = ['guide', 'picture', 'video', 'audio']

export function registerMedia(context: ToolsetContext) {
  const kit = helpers(context, TOOLSETS.scratch)
  const { sessionId, service, tool, record, load, change, standing, schema, limits } = kit
  const short = v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars)))
  const notes = v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars)))

  /** The row as it stands after a placement, for the answer. */
  const after = async (rowId: string) => {
    const view = await load()
    const number = view.session.rows.findIndex((row) => row.id === rowId) + 1
    const row = view.session.rows[number - 1]!
    return { row: number, inputs: rowInputs(view, row, number), ...standing(view, row) }
  }

  tool({
    name: 'place',
    input: v.strictObject({
      row: schema.ref, item: schema.ref, role: v.picklist(ROLES),
      at: v.optional(v.pipe(v.number(), v.minValue(0))),
      name: short, notes,
      use: short, audio: schema.flag, speaker: short, retention: short,
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { row, number } = rowNumbered(view.session.rows, data.row, `place(row=1, item="#3", role="${data.role}")`)
      const refused = rowRoleProblem(data.role, opensScene(view.session, row))
      if (refused) {
        const fix = `place(row=${number}, item="${data.item}", role="guide", at=${Math.max(0, row.seconds - 1)}) or place(row=${number}, item="${data.item}", role="last")`
        throw new Teach(refused, fix)
      }
      const entry = mediaNamed(view.media, data.item, { kinds: [KIND[data.role]], ready: true, example: `place(row=${number}, item="#3", role="${data.role}")` })
      if (data.role === 'guide' && data.at === undefined) throw new Teach('A guide picture needs its time: `at`, seconds from the start of the row.', `place(row=${number}, item="#${entry.number}", role="guide", at=${Math.round(row.seconds / 2)})`)
      if (data.at !== undefined && data.at > row.seconds) throw new Teach(`Row ${number} runs ${row.seconds} s: \`at\` must be inside it.`, `place(row=${number}, item="#${entry.number}", role="${data.role}", at=${Math.round(row.seconds / 2)})`)
      try {
        await service().placeInRow(sessionId, row.id, {
          media: entry.item.id, role: data.role,
          options: {
            ...data.at !== undefined ? { at: data.at } : {}, ...data.name ? { name: data.name } : {}, ...data.notes !== undefined ? { notes: data.notes } : {},
            ...data.use ? { use: data.use } : {}, ...data.audio !== undefined ? { audio: data.audio } : {},
            ...data.speaker ? { speaker: data.speaker } : {}, ...data.retention ? { retention: data.retention } : {},
          },
        })
      } catch (error) {
        throw new Teach(errorText(error), `read_scratch(row=${number}) shows the row's inputs; then place(...) again`)
      }
      record('media', `Placed ${mediaWord(entry)}`, `row ${number} ${data.role.replace('_', ' ')}`)
      const name = data.role === 'picture' ? (data.name || entry.item.label) : null
      return {
        output: {
          ok: true, ...await after(row.id),
          ...name ? { note: `Name it in the row's words as {{${name}}} where it appears (the reference model never sees a picture the words leave unnamed).` } : {},
        },
      }
    },
  })

  tool({
    name: 'unplace',
    input: v.strictObject({ row: schema.ref, role: v.picklist(ROLES), index: v.optional(v.union([v.pipe(v.number(), v.integer(), v.minValue(1)), v.literal('all')])) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { row, number } = rowNumbered(view.session.rows, data.row, `unplace(row=1, role="${data.role}")`)
      if (LISTS.includes(data.role) && data.index === undefined) throw new Teach(`Say which ${data.role} to take out (1 is the first, as read_scratch lists them), or "all".`, `unplace(row=${number}, role="${data.role}", index=1)`)
      try {
        await service().unplaceInRow(sessionId, row.id, { role: data.role, ...typeof data.index === 'number' ? { index: data.index - 1 } : {} })
      } catch (error) {
        throw new Teach(errorText(error), `read_scratch(row=${number})`)
      }
      record('media', 'Took an input out', `row ${number} ${data.role.replace('_', ' ')}`)
      return { output: { ok: true, ...await after(row.id) } }
    },
  })

  tool({
    name: 'move_guide',
    input: v.strictObject({ row: schema.ref, guide: v.pipe(v.number(), v.integer(), v.minValue(1)), at: v.pipe(v.number(), v.minValue(0)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { row, number } = rowNumbered(view.session.rows, data.row, 'move_guide(row=1, guide=1, at=3)')
      if (!row.media.guides[data.guide - 1]) throw new Teach(`Row ${number} has ${row.media.guides.length ? `guides 1 to ${row.media.guides.length}` : 'no guides'}.`, row.media.guides.length ? `move_guide(row=${number}, guide=1, at=${data.at})` : `place(row=${number}, item="#3", role="guide", at=${data.at})`)
      await service().retimeRowGuide(sessionId, row.id, { index: data.guide - 1, at: data.at })
      record('media', 'Moved a guide', `row ${number} guide ${data.guide} to ${data.at} s`)
      return { output: { ok: true, ...await after(row.id) } }
    },
  })
}
