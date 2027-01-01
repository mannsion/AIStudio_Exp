import * as v from 'valibot'
import { errorText, type AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import type { ScratchTake, ScratchView } from '../../contracts/types'
import { TOOLSETS } from '../../contracts/targets'
import { chosenTake, continuesStale, openingOf, opensScene, stitchPlan } from '../../domain/rows'
import { etaSeconds, isBusy, jobWord, mediaWord, binOf, problemsOfRow, rowNumbered, rowTakes, takeOfRow, takesAtAnotherLength, Teach, workLines } from './handles'
import { helpers } from './tools'

/**
 * Bit's tools for the takes and the stitch (agent doc toolsets/video-scratch): render a row, choose its take, stitch the string,
 * wait, cancel. Nothing blocks for minutes: `render_row` answers at once with the take numbers and `wait` holds at most
 * `policies.video.scratch.waitMs`, showing what runs.
 */

type Kit = ReturnType<typeof helpers>

/** The runs among `ids` (takes and media) still going. */
const busyIn = (view: ScratchView, ids: readonly string[]) => [
  ...view.takes.filter((take) => ids.includes(take.id) && isBusy(take)).map((take) => take.id),
  ...view.media.filter((item) => ids.includes(item.id) && item.state === 'running').map((item) => item.id),
]

/**
 * Waits at most `ms` for these runs (takes and media ids) to stop, polling the session every few seconds so the turn shows a
 * live line ("take 2: Sampling · step 12/20, about 40 s left") and is never idle-stopped. Giving up cancels nothing. Returns
 * the session as it is then.
 */
export async function follow(context: ToolsetContext, kit: Pick<Kit, 'load' | 'service' | 'sessionId'>, ids: readonly string[], ms: number, label: string): Promise<ScratchView> {
  const activity = context.record({ kind: 'wait', label, status: 'running', detail: null, imageId: null, targetId: kit.sessionId })
  let view = await kit.load()
  try {
    for (const deadline = Date.now() + ms; ;) {
      if (!busyIn(view, ids).length || Date.now() >= deadline || context.signal.aborted) break
      context.update(activity, { detail: workLines(view, kit.service().jobs(kit.sessionId)).join(' · ') || null })
      await kit.service().wait(kit.sessionId, [...ids], Math.min(2500, Math.max(250, deadline - Date.now())), context.signal)
      view = await kit.load()
    }
  } finally {
    context.update(activity, { status: context.signal.aborted ? 'cancelled' : 'done', detail: busyIn(view, ids).length ? 'still running' : null })
  }
  return view
}

/** One take in a tool result. */
function takeResult(view: ScratchView, take: ScratchTake, kit: Kit) {
  const job = kit.service().jobs(kit.sessionId).find((item) => item.ownerId === take.id && item.running)
  const eta = take.state === 'running' || take.state === 'queued' ? etaSeconds(take, view.takes) : null
  const row = view.session.rows.findIndex((item) => item.id === take.rowId)
  return {
    take: take.number, ...row >= 0 ? { row: row + 1 } : {}, state: take.state, seed: take.tuning.seed,
    ...take.state === 'running' ? { progress: jobWord(job), ...eta !== null ? { seconds_left: eta } : {} } : {},
    ...take.state === 'queued' ? { progress: 'waiting its turn', ...eta !== null ? { about_seconds: eta } : {} } : {},
    ...take.seconds !== null ? { seconds: take.seconds } : {}, ...take.error ? { error: take.error } : {},
  }
}

export function registerTakes(context: ToolsetContext) {
  const kit = helpers(context, TOOLSETS.scratch)
  const { sessionId, service, policy, tool, record, load, schema } = kit

  tool({
    name: 'render_row', input: v.strictObject({ row: schema.ref, takes: v.optional(schema.count(1, 16)) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { row, number } = rowNumbered(view.session.rows, data.row, 'render_row(row=1)')
      // a scene opens on a picture drawn with the session's picture setup unless /config says words: Bit draws it before he renders
      if (view.session.kind !== 'test' && opensScene(view.session, row)) {
        const start = row.first ? view.media.find((item) => item.id === row.first) : undefined
        if (start?.state === 'running') throw new Teach(`Row ${number}'s opening picture is still being drawn: render it once the picture is there.`, `wait(), then render_row(row=${number})`)
        if (!start && openingOf(view.session) === 'picture') {
          throw new Teach(
            `Row ${number} opens ${number === 1 ? 'the string' : 'a new scene'} and this session opens every scene on a picture drawn with its picture setup (/config › Pictures), and the row has none yet. Draw it first: a still of the row's first frame (the place, the light, each person as the cast describes them and what they wear, the framing), written the way your picture engine guide says; then render.`,
            `make_picture(row=${number}, prompt="..."), then render_row(row=${number})`,
          )
        }
      }
      const problems = problemsOfRow(view.session, row, view.takes)
      if (problems.length) {
        throw new Teach(`Row ${number} cannot render yet: ${problems.slice(0, 4).join(' ')}`, number > 1 && problems[0]!.includes('no finished take') ? `render_row(row=${number - 1})` : `read_scratch(row=${number}) shows what is missing; fix it, then render_row(row=${number})`)
      }
      const max = policy().variationsMax
      if (data.takes !== undefined && data.takes > max) throw new Teach(`A render makes at most ${max} takes.`, `render_row(row=${number}, takes=${max})`)
      let made: ScratchTake[]
      try { made = await service().renderRow(sessionId, row.id, data.takes !== undefined ? { variations: data.takes } : {}) } catch (error) {
        throw new Teach(errorText(error), `read_scratch(row=${number}) shows the row; fix what it says, then render_row(row=${number})`)
      }
      const after = await load()
      record('render', made.length === 1 ? `Rendered take ${made[0]!.number} of row ${number}` : `Rendered takes ${made.map((take) => take.number).join(', ')} of row ${number}`, null)
      return {
        output: {
          ok: true, row: number, takes: made.map((take) => takeResult(after, after.takes.find((item) => item.id === take.id) ?? take, kit)),
          next: 'Takes take minutes: wait() follows them and reports progress; meanwhile tell the user what to expect. The first finished take is chosen for the row; choose_take switches to another.',
        },
      }
    },
  })

  tool({
    name: 'choose_take', input: v.strictObject({ row: schema.ref, take: schema.ref }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const { row, number } = rowNumbered(view.session.rows, data.row, 'choose_take(row=1, take=1)')
      const take = takeOfRow(view.takes, row, number, data.take)
      if (take.state !== 'ready') {
        throw new Teach(`Take ${take.number} is ${take.state}${take.state === 'failed' && take.error ? ` (${take.error})` : ''}; only a finished take can be chosen.`, take.state === 'running' || take.state === 'queued' ? 'wait()' : `render_row(row=${number})`)
      }
      try { await service().chooseTake(sessionId, row.id, take.id) } catch (error) { throw new Teach(errorText(error), 'read_scratch()') }
      const after = await load()
      // the rows below that were made from another take of this row must be rendered again
      const stale = after.session.rows.flatMap((item, index) => {
        if (index < number) return []
        const chosen = chosenTake(item, after.takes)
        return chosen && continuesStale(after.session, item, chosen, after.takes) ? [index + 1] : []
      })
      record('take', `Chose take ${take.number} for row ${number}`, null)
      return {
        output: {
          ok: true, row: number, chosen: take.number,
          ...stale.length ? { render_again: stale, note: `Rows ${stale.join(', ')} were made from another take of row ${number}: render them again so the string joins.` } : {},
        },
      }
    },
  })

  tool({
    name: 'stitch', input: v.strictObject({}),
    run: async (): Promise<AgentToolResult> => {
      const view = await load()
      const plan = stitchPlan(view.session, [...view.takes])
      if (plan.problems.length) throw new Teach(`The string cannot be stitched yet: ${plan.problems.slice(0, 4).join(' ')}`, 'read_scratch() shows each row; render_row(row=1) for a row without a take')
      let item
      try { item = await service().stitch(sessionId) } catch (error) { throw new Teach(errorText(error), 'read_scratch()') }
      record('stitch', 'Stitched the string', `${plan.clips.length} rows`)
      const after = await follow(context, kit, [item.id], policy().waitMs, 'Stitching the string')
      const entry = binOf(after.media).find((other) => other.item.id === item.id)
      const state = entry?.item.state ?? item.state
      if (state === 'failed') throw new Teach(`The stitch failed${entry?.item.error ? `: ${entry.item.error}` : ''}.`, 'stitch()')
      return {
        output: {
          ok: true, stitched: entry ? mediaWord(entry) : item.label, state,
          next: state === 'running' ? 'Still joining the takes: wait(), then read_scratch() shows the stitched video.' : 'Done: the user can watch the whole string with its sound.',
        },
      }
    },
  })

  tool({
    name: 'wait', input: v.strictObject({ ms: v.optional(v.pipe(v.number(), v.minValue(250))) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      const ids = [...view.takes.filter(isBusy).map((take) => take.id), ...view.media.filter((item) => item.state === 'running').map((item) => item.id)]
      if (!ids.length) return { output: { ok: true, running: 0, note: 'Nothing is running.' } }
      const ms = Math.min(data.ms ?? policy().waitMs, policy().waitMs)
      const started = Date.now()
      const after = await follow(context, kit, ids, ms, 'Waiting for the work to finish')
      const running = busyIn(after, ids)
      return {
        output: {
          ok: true, waited_seconds: Math.round((Date.now() - started) / 1000), running: running.length,
          takes: after.takes.filter((take) => ids.includes(take.id)).sort((a, b) => a.number - b.number).map((take) => takeResult(after, take, kit)),
          ...after.media.some((item) => ids.includes(item.id)) ? { pictures: binOf(after.media).filter((entry) => ids.includes(entry.item.id)).map((entry) => mediaWord(entry)) } : {},
          ...running.length ? { next: `${running.length} still running (the waits are short on purpose): wait() again, or tell the user how it is going.` } : { next: 'Finished. The user can watch the takes; choose_take picks the one a row uses.' },
        },
      }
    },
  })

  tool({
    name: 'cancel', input: v.strictObject({ row: v.optional(schema.ref), take: v.optional(schema.ref) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      let targets: ScratchTake[]
      if (data.take !== undefined) {
        if (data.row !== undefined) { const { row, number } = rowNumbered(view.session.rows, data.row, 'cancel(row=1, take=2)'); targets = [takeOfRow(view.takes, row, number, data.take)] } else {
          const number = Number(String(data.take).replace(/^\s*(take\s*)?#?/i, ''))
          const found = view.takes.find((take) => take.number === number)
          if (!found) throw new Teach(`There is no take ${String(data.take)}.`, 'read_scratch()')
          targets = [found]
        }
      } else if (data.row !== undefined) {
        const { row } = rowNumbered(view.session.rows, data.row, 'cancel(row=1)')
        targets = rowTakes(view.takes, row)
      } else targets = view.takes
      const busy = targets.filter(isBusy)
      if (!busy.length) throw new Teach('Nothing to stop: no take is waiting or running there.', 'read_scratch()')
      for (const take of busy) await service().cancelTake(sessionId, take.id)
      record('take', busy.length === 1 ? `Stopped take ${busy[0]!.number}` : `Stopped ${busy.length} takes`, null)
      return { output: { ok: true, stopped: busy.map((take) => take.number), note: 'A stopped take stays on its row as cancelled.' } }
    },
  })

  tool({
    name: 'delete_takes', input: v.strictObject({ row: v.optional(schema.ref), take: v.optional(schema.ref), other_length: v.optional(v.boolean()) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const view = await load()
      let targets: ScratchTake[]
      if (data.other_length) {
        if (data.row !== undefined || data.take !== undefined) throw new Teach('other_length deletes every take made at another length than its row runs: leave row and take out.', 'delete_takes(other_length=true)')
        targets = takesAtAnotherLength(view)
        if (!targets.length) throw new Teach('Every take already runs its row\'s length.', 'read_scratch()')
      } else if (data.row !== undefined) {
        const { row, number } = rowNumbered(view.session.rows, data.row, 'delete_takes(row=2)')
        targets = data.take !== undefined ? [takeOfRow(view.takes, row, number, data.take)] : rowTakes(view.takes, row)
        if (!targets.length) throw new Teach(`Row ${number} has no takes.`, 'read_scratch()')
      } else {
        throw new Teach('Say which takes: a row (and one of its takes), or other_length=true for every take made at another length than its row runs.', 'delete_takes(other_length=true)')
      }
      // a running take is stopped first; the rows that chose a deleted take have none until they render again
      for (const take of targets) await service().deleteTake(sessionId, take.id)
      const after = await load()
      const bare = after.session.rows.flatMap((row, index) => chosenTake(row, after.takes) ? [] : [index + 1])
      record('take', targets.length === 1 ? `Deleted take ${targets[0]!.number}` : `Deleted ${targets.length} takes`, null)
      return {
        output: {
          ok: true, deleted: targets.map((take) => take.number),
          ...bare.length ? { rows_without_a_take: bare, note: `Render them from the top: render_row(row=${bare[0]}) first; a later row renders once the row above has a finished take.` } : {},
        },
      }
    },
  })
}
