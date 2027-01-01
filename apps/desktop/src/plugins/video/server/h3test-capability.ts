import { H3_LIMITS, H3_SECONDS } from '~/lib/video/h3'
import { H3_RECIPE_IDS, type H3RecipeId, type ScratchVideo } from '../scratch/contracts/types'
import type { H3TestPicture, VideoH3TestServer } from '~/lib/plugins/capabilities/video-h3test'
import type { ScratchService } from '../scratch/server/service-types'

/**
 * The `video-h3test@1` server capability: a new H3Test session whose videos hold the pictures as references (each a copy through
 * the picture registry, keeping its metadata): guidance for who and what is seen, never a start frame the video opens on. A refusal removes the
 * session again: nothing half-sent is left behind.
 */
export function createVideoH3TestServer(
  service: Pick<ScratchService, 'create' | 'remove' | 'importPictures' | 'placeInRow' | 'change'>,
  startLoop: (sessionId: string, plan: { goal: string; shots: number | null; mode: 'fresh' | 'continue'; recipe: H3RecipeId; notes: Record<string, string> }) => Promise<unknown> = defaultStartLoop,
  describe: (picture: H3TestPicture) => Promise<string | null> = defaultDescribe,
): VideoH3TestServer {
  return {
    async send(pictures, name, options = {}) {
      if (!pictures.length) throw new Error('There is nothing to send.')
      const layout = options.layout ?? (options.auto && pictures.length > 1 ? 'videos' : 'references')
      if (layout === 'references' && pictures.length > H3_LIMITS.pictures) throw new Error(`A shot takes at most ${H3_LIMITS.pictures} reference pictures: send fewer, or one video each.`)
      const recipe = (H3_RECIPE_IDS as readonly string[]).includes(options.recipe ?? '') ? options.recipe as H3RecipeId : 'fastest'
      // a batch of pictures is always one original video each; a single picture may be carried on
      const mode = layout === 'videos' && pictures.length > 1 ? 'fresh' : options.mode ?? 'fresh'
      const session = await service.create({ kind: 'test', name: name.trim() })
      try {
        // the setup the loop renders with: length, shape, the recipe's LoRAs
        await service.change(session.id, { kind: 'length', seconds: Math.min(H3_SECONDS.max, Math.max(H3_SECONDS.min, options.seconds ?? H3_SECONDS.max)) })
        if (options.aspect) await service.change(session.id, { kind: 'video', video: { aspect: options.aspect as ScratchVideo['aspect'] } })
        if (options.loras?.length) await service.change(session.id, { kind: 'recipe', recipe, choice: { loras: options.loras } })
        const notes: Record<string, string> = {}
        if (layout === 'videos') {
          let rows = session.rows
          for (const [index, picture] of pictures.entries()) {
            const [item] = await service.importPictures(session.id, [picture.ref])
            if (!item) throw new Error(`"${picture.label}" could not be brought in.`)
            if (index > 0) rows = (await service.change(session.id, { kind: 'addRow', after: rows.at(-1)!.id })).rows
            const row = rows.at(-1)!
            if (index > 0) await service.change(session.id, { kind: 'row', rowId: row.id, row: { linked: false } })
            await service.placeInRow(session.id, row.id, { media: item.id, role: 'picture', options: { name: item.label.trim() || 'Picture' } })
            const note = await describe(picture).catch(() => null)
            if (note) notes[row.id] = note
          }
          if (options.auto !== false) await startLoop(session.id, { goal: options.instructions?.trim() ?? '', shots: pictures.length, mode: 'fresh', recipe, notes })
          return { sessionId: session.id }
        }
        const row = session.rows[0]
        if (!row) throw new Error('The new session has no video.')
        const items = []
        // one at a time, so the bin keeps the order they were sent in
        for (const picture of pictures) items.push(...await service.importPictures(session.id, [picture.ref]))
        const taken = new Set<string>()
        for (const [index, item] of items.entries()) {
          // a reference's name must be unique in the cast: the same label twice gets a number
          let name = (item.label.trim() || 'Picture'), n = 2
          while (taken.has(name.toLowerCase())) name = `${item.label.trim() || 'Picture'} ${n++}`
          taken.add(name.toLowerCase())
          await service.placeInRow(session.id, row.id, { media: item.id, role: 'picture', options: { name } })
        }
        const note = await describe(pictures[0]!).catch(() => null)
        if (note) notes[row.id] = note
        if (options.auto) await startLoop(session.id, { goal: options.instructions?.trim() ?? '', shots: null, mode, recipe, notes })
      } catch (error) {
        await service.remove(session.id).catch(() => {})
        throw error
      }
      return { sessionId: session.id }
    },
  }
}

/** The loop runs on the server (scratch/server/h3run.ts), under the request's tab: it asks Bit for each prompt and renders. */
async function defaultStartLoop(sessionId: string, plan: { goal: string; shots: number | null; mode: 'fresh' | 'continue'; recipe: H3RecipeId; notes: Record<string, string> }) {
  const { setRunOn } = await import('../scratch/server/h3run')
  await setRunOn(sessionId, true, plan)
}

/** How a picture was made, from its metadata (a Make picture: the user's request, the session's concept and rules, the prompt drawn). */
async function defaultDescribe(picture: H3TestPicture): Promise<string | null> {
  const [{ pictureMetadata }, { activeFileStore }] = await Promise.all([import('~/server/pictures/registry'), import('~/server/workspaces/session')])
  const made = (await pictureMetadata(activeFileStore(), picture.ref))?.made
  if (!made) return null
  const parts = [
    made.request ? `the user asked for "${made.request.slice(0, 600)}"` : '',
    made.brief?.concept ? `concept "${made.brief.concept.slice(0, 400)}"` : '',
    made.brief?.goal ? `goal "${made.brief.goal.slice(0, 300)}"` : '',
    made.brief?.rules.length ? `rules: ${made.brief.rules.slice(0, 8).join('; ').slice(0, 600)}` : '',
    made.prompt ? `drawn from the prompt "${made.prompt.slice(0, 1200)}"` : '',
  ].filter(Boolean)
  return parts.length ? `"${picture.label}", made in Image › Make: ${parts.join('; ')}.` : null
}
