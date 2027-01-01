import * as v from 'valibot'
import { errorText, type AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { ScratchView } from '../../contracts/types'
import { TOOLSETS } from '../../contracts/targets'
import { opensScene } from '../../domain/rows'
import { binOf, clip, mediaNamed, mediaWord, rowNumbered, Teach } from './handles'
import { follow } from './take-tools'
import { helpers } from './tools'

/**
 * Bit's tools for the picture a scene opens on (agent doc toolsets/video-scratch): draw one for a row that opens a scene (row 1, a
 * new scene) with the session's picture setup (Bit does not change the setup) or use a picture already in the bin. The picture is
 * on the row at once; it takes a minute at most, so `make_picture` waits up to `policies.video.scratch.waitMs` and then answers
 * with what still runs.
 */

export function registerPictures(context: ToolsetContext) {
  const kit = helpers(context, TOOLSETS.scratch)
  const { sessionId, service, policy, tool, record, load, editRow, standing, schema, limits } = kit
  const long = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.longTextChars))

  /** The row a call names, when it opens a scene (a later row that continues has no start picture of its own). */
  const sceneRow = (view: ScratchView, ref: string | number, example: string) => {
    if (!view.session.rows.length) throw new Teach('The string has no rows yet: row 1 opens on the first picture.', 'add_row(shot="...")')
    const found = rowNumbered(view.session.rows, ref, example)
    if (!opensScene(view.session, found.row)) {
      throw new Teach(`Row ${found.number} continues row ${found.number - 1}: it opens on that row's last frames, not on a picture. Make it a new scene first when it starts somewhere new.`, `set_row(row=${found.number}, new_scene=true)`)
    }
    return found
  }

  tool({
    name: 'make_picture', input: v.strictObject({ row: schema.ref, prompt: long, seed: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))), negative: schema.text }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { number } = sceneRow(view, data.row, 'make_picture(row=1, prompt="...")')
      let made
      try {
        made = await service().makePicture(sessionId, { prompt: data.prompt, count: 1, label: clip(data.prompt, 40), ...data.seed !== undefined ? { seed: data.seed } : {}, ...data.negative ? { negative: data.negative } : {} })
      } catch (error) {
        throw new Teach(errorText(error), `read_scratch(row=${number}) shows the row; the picture setup is the user's (/config › Pictures): tell them what it says`)
      }
      const item = made[0]!
      // on the row at once, as the page's Make does: its Start tile shows it being drawn
      await editRow(number, () => ({ first: item.id }), `make_picture(row=${number}, prompt="...")`)
      record('picture', `Drawing row ${number}'s opening picture`, clip(data.prompt, 90))
      const after = await follow(context, kit, [item.id], policy().waitMs, `Drawing row ${number}'s opening picture`)
      const entry = binOf(after.media).find((other) => other.item.id === item.id)
      if (!entry || entry.item.state === 'running') return { output: { ok: true, row: number, item: entry ? `#${entry.number}` : item.label, state: 'running', next: `It is on row ${number} and still being drawn: wait() before render_row(row=${number}).` } }
      if (entry.item.state === 'failed') throw new Teach(`The picture failed${entry.item.error ? `: ${clip(entry.item.error, 120)}` : ''}.`, `make_picture(row=${number}, prompt="...") to try again`)
      const done = await load()
      const row = done.session.rows.find((one) => one.id === view.session.rows[number - 1]!.id) ?? done.session.rows[number - 1]!
      return {
        output: {
          ok: true, item: mediaWord(entry), row: number, ...standing(done, row),
          note: `Row ${number} opens on it (with references it is pinned at 0 s). H3 never sees the picture's words: the row's shot opens on the same moment in H3's words (the place, the light, each person and what they wear, the framing), then the action.`,
        },
      }
    },
  })

  tool({
    name: 'use_picture', input: v.strictObject({ row: schema.ref, item: schema.ref }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { number } = sceneRow(view, data.row, 'use_picture(row=1, item="#3")')
      const entry = mediaNamed(view.media, data.item, { kinds: ['picture'], ready: true, example: `use_picture(row=${number}, item="#3")` })
      const { view: done, row } = await editRow(number, () => ({ first: entry.item.id }), `use_picture(row=${number}, item="#3")`)
      record('picture', `Set row ${number}'s opening picture`, mediaWord(entry))
      return { output: { ok: true, row: number, start_picture: mediaWord(entry), ...standing(done, row), note: `Takes of row ${number} made before this are from the old picture (with references it is pinned at 0 s); render_row(row=${number}) again.` } }
    },
  })
}
