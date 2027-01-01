import * as v from 'valibot'
import { useConfiguredTool } from '~/server/agents/tools'
import { videoScoutTools } from '~/server/scout/video-tools'
import type { AgentToolResult } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { KIND_VIEWS, type DrawingView, type Entity, type EngineChoice } from '../../contracts/types'
import type { FinishOp } from '../../contracts/types'
import { engineRegistry } from '~/lib/engines'
import { bareOn, drawOn, editOn } from '../../domain/defaults'
import { entitySetups, jobSetups, withJobChange } from '../../domain/pictures'
import { deriveScript, sexOf } from '../../domain/derive'
import { checksOf } from '../../domain/drive'
import { canvasFrom, canvasName } from '../../domain/canvas'
import { appearanceNamed, entityNamed, key, needsLook, seenItem, shotNamed, shotsInOrder, shotsNamed, Teach, VIEWS, whyNot } from './handles'
import { cleanTags, drivenAnswer, kit } from './kit'
import { drawPromptStyle, jobChoice } from '../pictures'
import { installedPictureLoras, installedVideoLoras, loraChoices, LORA_RANGE, loraWords, pictureLoraEngine, type InstalledLora } from './loras'

/**
 * The make toolset (agent doc toolsets/video-scripts-make): drawings, frames, takes and their finishing runs. Work is queued and
 * returns at once; the newest finished take is a shot's take and the user can pick another, never Bit; drawings are used as soon as they are drawn. A take is refused when its shot is not ready, with what is missing.
 */

const view = v.picklist(VIEWS)

/** Words in a LoRA's name that say it is made for a woman's body, or a man's. */
const WOMANS_BODY = /breast|boob|b!g ?b0dy|b!gb0dy|big ?body|figure|curv|pussy|vagina|vulva|nipple|female|woman|girl|busty|hips/i
const MANS_BODY = /penis|cock|dick|phallus|male\b|\bman\b|muscular|abs\b|balls/i
/** Whether a character's card says a woman or a man (null when it does not say): the domain's one reading of it. */
const cardSex = (card: string): 'woman' | 'man' | null => { const sex = sexOf({ card }); return sex === 'person' ? null : sex }

/** Words in a LoRA's name that say it is made for one sexual position or act (it belongs on the shots that show it). */
const POSITION_WORDS = /missionary|\bpov\b|doggy|cowgirl|blow ?job|hand ?job|foot ?job|tit ?job|paizuri|deep ?throat|spooning|\b69\b|\banal\b|\boral\b|cunnilingus|fellatio|creampie|cum ?shot|fingering|masturbat|standing sex|lap ?dance|\bposition/i

/** The views of an entity in the order the World shows them, and the first one with no picture yet (else the first view, to draw it again). */
function nextView(entity: Entity, appearanceId: string, side: string | null): DrawingView {
  const drawings = entity.appearances.find((look) => look.id === appearanceId)?.drawings ?? []
  const views = KIND_VIEWS[entity.kind]
  return views.find((one) => !drawings.some((drawing) => drawing.view === one && (drawing.side ?? null) === side && drawing.item)) ?? views[0]!
}

/** "June front" or "June Green coat side": the drawing a model names the way the World shows it. */
function drawingNamed(entities: readonly Entity[], words: string, example: string): { entity: Entity; appearance: string | undefined; view: DrawingView } {
  const text = key(words).replace('three quarter', 'three-quarter')
  const entity = [...entities].sort((a, b) => b.name.length - a.name.length).find((one) => text.startsWith(key(one.name)))
  const found = VIEWS.find((one) => text.endsWith(one))
  if (!entity || !found) throw new Teach(`"${words}" is not a drawing. Name it as its entity and view ("June front"), or give entity and view.`, example)
  const middle = text.slice(key(entity.name).length, text.length - found.length).trim()
  return { entity, appearance: middle || undefined, view: found }
}

/** What a finishing run is called in a call, and the run the service knows it as. */
const FINISH_OPS: Record<string, FinishOp> = { '48 fps': 'fps48', '60 fps': 'fps60', upscale: 'upscale', 'fix sound': 'sound', 'refine faces': 'faces' }

export function registerMake(context: ToolsetContext) {
  const { tool, record, load, apply, service, backend, sessionId, actor, schema, describe } = kit(context, 'video-scripts-make')
  const { name } = schema
  const takes = v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(4)))

  /**
   * On a tag-prompted draw engine (SDXL Illustrious, NoobAI, Pony) with no Danbooru tags yet on the entity (or on the look, when it
   * has a description): asks the turn's model once for them (doc section Tags request) and saves the answer. Without an ask the
   * drawing goes on and the prompt builder falls back to the card's words. Answers what was written, or null.
   */
  const tagsBeforeDrawing = async (entity: Entity, look: Entity['appearances'][number]): Promise<string | null> => {
    if (!context.ask) return null
    const { session, adultContent } = await load()
    if (await drawPromptStyle(await jobChoice(session, 'draw', entity)) !== 'tags') return null
    const onLook = Boolean(look.description?.trim())
    // tags that do not read as tags (a chat reply or prose saved before they were checked) count as none, so they are asked for again
    const has = cleanTags((onLook ? (look as { tags?: string }).tags : (entity as { tags?: string }).tags) ?? '')
    if (has) return null
    // every word the model reads is the doc's (Tags request), as the instruction and as the request itself: a bare name as the
    // request was read as a greeting ("hi mika! how can i help you today?")
    const name = onLook ? `${entity.name} · ${look.label}` : entity.name
    const request = context.docs.render('toolsets/video-scripts-make', 'Tags request', {
      kind: entity.kind, name, card: entity.card, look: onLook ? look.description : '', adult: adultContent === true, style: session.story.style ?? '',
    })
    const answer = await context.ask({ source: { kind: 'agent', label: 'Scripts tags' }, label: 'Danbooru tags', system: request, prompt: request })
    const tags = cleanTags(answer)
    if (!tags) return null
    await apply(onLook
      ? [{ type: 'appearance.update', entity: entity.id, id: look.id, patch: { tags } } as never]
      : [{ type: 'entity.update', id: entity.id, patch: { tags } } as never])
    return tags
  }

  tool({
    name: 'draw', input: v.strictObject({ entity: schema.reqName, appearance: schema.optRef, view: v.optional(view), side: name, instruction: schema.text, caption: schema.text, redraw: v.optional(v.boolean()) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const driven = drivenAnswer(context)
      if (driven) return driven
      const example = 'draw(entity="June", view="front")'
      const { session, items, adultContent } = await load()
      const entity = entityNamed(session, data.entity, undefined, example)
      if (data.side !== undefined && entity.kind !== 'place') throw new Teach(`${entity.name} is a ${entity.kind}: only a place has camera sides.`, example)
      // with no look or view named: the drawing the shots need first (its look, view and side), in story order, front first
      const needs = [...deriveScript(session, items, { adult: adultContent === true }).values()].flatMap((one) => one.needs).filter((need) => need.entity === entity.id)
      const look = data.appearance !== undefined
        ? appearanceNamed(entity, data.appearance, example)
        : entity.appearances.find((one) => one.id === (needs.find((need) => need.state === 'missing') ?? needs[0])?.appearance) ?? appearanceNamed(entity, undefined, example)
      const missing = needs.find((need) => need.appearance === look.id && need.state === 'missing' && (data.side === undefined || need.side === data.side))
      const side = data.side ?? (data.view === undefined ? missing?.side ?? null : null)
      const picked = data.view ?? missing?.view ?? nextView(entity, look.id, side)
      if (!KIND_VIEWS[entity.kind].includes(picked)) throw new Teach(`A ${entity.kind} is drawn in ${KIND_VIEWS[entity.kind].join(', ')}, not "${picked}".`, `draw(entity="${entity.name}", view="${KIND_VIEWS[entity.kind][0]}")`)
      // an engine prompted with Danbooru tags needs them: filled once, before the first drawing, from the card (or the look's words)
      const written = await tagsBeforeDrawing(entity, look)
      const item = await service().draw(sessionId, { entity: entity.id, appearance: look.id, view: picked, side, instruction: data.instruction ?? null, caption: data.caption ?? null, ...data.redraw ? { redraw: true } : {} }, actor())
      record('draw', `Drawing ${entity.name}`, `${look.label} · ${picked}`)
      return { output: { ok: true, queued: true, ...written ? { tags_written: written } : {}, drawing: `${entity.name} · ${look.label} · ${picked}`, state: item.state, brief: `Queued the ${picked} drawing of ${entity.name}. It is used as soon as it is drawn.` } }
    },
  })

  tool({
    name: 'draw_sheet', input: v.strictObject({ entity: schema.reqName, appearance: schema.optRef, caption: schema.text }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const driven = drivenAnswer(context)
      if (driven) return driven
      const example = 'draw_sheet(entity="June")'
      const { session } = await load()
      const entity = entityNamed(session, data.entity, undefined, example)
      const look = appearanceNamed(entity, data.appearance, example)
      // the sheet's front is the first drawing: a tag-prompted engine gets the entry's tags before it, as a single draw does
      const written = await tagsBeforeDrawing(entity, look)
      const made = await service().drawSheet(sessionId, { entity: entity.id, appearance: look.id, caption: data.caption ?? null }, actor())
      record('draw_sheet', `Drawing ${entity.name}'s references`, look.label)
      return { output: { ok: true, queued: made.length, ...written ? { tags_written: written } : {}, brief: made.length ? `Queued ${entity.name}'s reference sheet: the front first, then every other view drawn from it.` : `${entity.name}'s reference sheet is drawn or already being drawn.` } }
    },
  })

  tool({
    name: 'edit_drawing',
    input: v.strictObject({ item: schema.text, entity: name, appearance: schema.optRef, view: v.optional(view), side: name, instruction: schema.reqText }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const driven = drivenAnswer(context)
      if (driven) return driven
      const example = 'edit_drawing(entity="June", view="front", instruction="the same person, with her hair tied back")'
      const { session } = await load()
      const named = data.entity === undefined && data.item
        ? drawingNamed(session.entities, data.item, example)
        : { entity: entityNamed(session, data.entity ?? '', undefined, example), appearance: data.appearance, view: data.view }
      if (!named.view) throw new Teach('Say which view to change.', example)
      const look = appearanceNamed(named.entity, named.appearance, example)
      const drawing = look.drawings.find((one) => one.view === named.view && (one.side ?? null) === (data.side ?? null))
      if (!drawing?.item) throw new Teach(`${named.entity.name}'s ${named.view} drawing is not made yet.`, `draw(entity="${named.entity.name}", view="${named.view}")`)
      await service().editDrawing(sessionId, { item: drawing.item, instruction: data.instruction }, actor())
      record('edit_drawing', `Editing ${named.entity.name}`, `${look.label} · ${named.view}`)
      return { output: { ok: true, queued: true, brief: `Queued the change to ${named.entity.name}'s ${named.view} drawing.` } }
    },
  })

  tool({
    name: 'compose_frame', input: v.strictObject({ shot: schema.ref, role: v.optional(v.picklist(['first', 'last'])), instruction: schema.text, caption: schema.text, use: schema.names }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const driven = drivenAnswer(context)
      if (driven) return driven
      const example = 'compose_frame(shot=2, role="first")'
      // a frame asked for without its end is the shot's first frame (the scene drawing a take starts from)
      const role = data.role ?? 'first'
      const { session } = await load()
      const entry = shotNamed(session, data.shot, example)
      const entities = data.use?.map((one) => entityNamed(session, one, undefined, example).id) ?? null
      await service().composeFrame(sessionId, { shot: entry.shot.id, role, instruction: data.instruction ?? null, caption: data.caption ?? null, entities }, actor())
      record('compose_frame', `Composing the ${role} frame of shot ${entry.number}`)
      return { output: { ok: true, queued: true, shot: entry.number, brief: `Queued the ${role} frame of shot ${entry.number}.` } }
    },
  })

  tool({
    name: 'render', input: v.strictObject({ shots: v.union([schema.reqName, v.number(), v.array(schema.ref)]), takes }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const driven = drivenAnswer(context)
      if (driven) return driven
      const example = 'render(shots=[2])'
      const { session, items, adultContent } = await load()
      const entries = shotsNamed(session, data.shots, example)
      const derived = deriveScript(session, items, { adult: adultContent === true })
      const blocked = entries.filter((entry) => !derived.get(entry.shot.id)?.ready)
      if (blocked.length) {
        throw new Teach(blocked.slice(0, 4).map((entry) => `Shot ${entry.number} is not ready: ${whyNot(session, derived.get(entry.shot.id)!)}`).join(' '), `read_shot(shot=${blocked[0]!.number})`)
      }
      // with checks on, nothing renders from a picture nobody looked at: each frame the shot opens or ends on carries a verdict first
      for (const entry of checksOf(session) ? entries : []) {
        const one = derived.get(entry.shot.id)!
        for (const [role, used] of [['first', one.first], ['last', one.last]] as const) {
          const frame = used?.item ? items.find((item) => item.id === used.item && item.kind === 'frame') : undefined
          if (!frame) continue
          if (needsLook(frame)) throw new Teach(`Shot ${entry.number}'s ${role} frame has not been looked at: judge it before rendering.`, `look(shot=${entry.number}, what="frame", role="${role}") then judge(shot=${entry.number}, what="frame", role="${role}", ok=true|false, problems=["..."])`)
          if (frame.check && !frame.check.ok) throw new Teach(`Shot ${entry.number}'s ${role} frame failed its check (${frame.check.problems[0] ?? 'no reason given'}): draw it again before rendering.`, `compose_frame(shot=${entry.number}, role="${role}", instruction="...")`)
        }
      }
      const made = await service().render(sessionId, { shots: entries.map((entry) => entry.shot.id), ...data.takes ? { takes: data.takes } : {} }, actor())
      record('render', `Rendering ${entries.length} shots`, `${made.length} takes`)
      return { output: { ok: true, queued: made.length, shots: entries.map((entry) => entry.number), brief: `Queued ${made.length} take${made.length === 1 ? '' : 's'}: one new take per shot. The newest take to finish becomes the shot's take; the user can pick an older one.` } }
    },
  })

  tool({
    name: 'judge', input: v.strictObject({ shot: schema.optRef, item: schema.optRef, what: schema.text, role: v.optional(v.picklist(['first', 'last'])), ok: v.boolean(), problems: v.optional(v.array(schema.reqText)), ends: schema.text }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'judge(shot=3, ok=true, ends="Theo lies on his back on the bed, head on the pillow; Mara sits upright astride his hips facing him, her hands on his chest")'
      const { session, items } = await load()
      const seen = seenItem(session, items, data, example)
      const problems = (data.problems ?? []).filter((one) => one.trim())
      if (!data.ok && !problems.length) throw new Teach('Say what is wrong with it: problems is a list of plain sentences.', example)
      // a doubt is a fail: a verdict that names a problem (a slip called minor included) cannot pass
      if (data.ok && problems.length) throw new Teach(`You named a problem (${problems[0]}), so it fails: judge it ok=false with the problems, then remake it. problems lists only what is wrong; a passed one has none.`, `judge(${seen.shot ? `shot=${seen.shot.number}, ` : ''}what="${seen.what}", ok=false, problems=[${problems.map((one) => JSON.stringify(one)).join(', ')}])`)
      const ends = data.ends?.trim() ?? ''
      if (data.ok && seen.what === 'take' && !ends) throw new Teach('A passed take needs ends: one or two sentences on how it ends (who is where, lying or sitting, facing which way, holding what), since the next shot opens on them.', example)
      const number = seen.shot?.number
      const redo = seen.what === 'take' ? `render(shots=[${number}]) for a new take (a new seed), or fix the words first with set_events`
        : seen.what === 'frame' ? `compose_frame(shot=${number}, role="${seen.item.for.role === 'last' ? 'last' : 'first'}", instruction="...") again, with an instruction naming the fix`
          : `edit_drawing or draw again, with an instruction naming the fix`
      // the rules' verdict is the floor: a model cannot pass a take whose framing or light the rules already failed
      const rules = seen.item.check?.rules
      if (data.ok && rules && !rules.ok) throw new Teach(`The rules check fails (${rules.problems.join('; ')}), so it cannot pass. Fix the cause, then ${redo}.`, example)
      await backend().store.updateItem(sessionId, seen.item.id, (item) => ({
        ...item,
        check: {
          by: 'model', ok: data.ok, problems, at: Date.now(), ...ends ? { ends } : {},
          ...rules ? { rules } : {}, ...seen.item.check?.signals ? { signals: seen.item.check.signals } : {},
        },
      }))
      record('judge', `Judged ${seen.what} "${seen.item.label}"`, data.ok ? 'passed' : problems[0] ?? 'failed')
      return {
        output: {
          ok: true, judged: `${seen.what} "${seen.item.label}"`, verdict: data.ok ? 'passed' : 'failed', ...problems.length ? { problems } : {},
          brief: data.ok ? 'Noted as passed.' : `Noted as failed. Next: ${redo}.`,
        },
      }
    },
  })

  tool({
    name: 'discard_takes', input: v.strictObject({ shots: v.union([schema.reqName, v.number(), v.array(schema.ref)]), only_stale: v.optional(v.boolean()) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'discard_takes(shots="2", only_stale=true)'
      const { session, items, adultContent } = await load()
      const entries = shotsNamed(session, data.shots, example)
      const derived = deriveScript(session, items, { adult: adultContent === true })
      // a take made for older words, states or inputs than its shot has now, or every take of the shots
      const gone = items.filter((item) => item.kind === 'take' && entries.some((entry) => entry.shot.id === item.for.shot)
        && (!data.only_stale || item.key !== derived.get(item.for.shot ?? '')?.key))
      for (const take of gone) await service().removeItem(sessionId, take.id)
      record('discard-takes', `Threw out ${gone.length} take${gone.length === 1 ? '' : 's'}`, entries.map((entry) => `shot ${entry.number}`).join(', '))
      return { output: { ok: true, discarded: gone.length, brief: gone.length ? `Threw out ${gone.length} takes.` : 'No takes to throw out.' } }
    },
  })
  tool({
    name: 'finish_take', input: v.strictObject({ shot: schema.ref, op: v.picklist(Object.keys(FINISH_OPS)), take: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'finish_take(shot=2, op="upscale")'
      const { session, items, adultContent } = await load()
      const entry = shotNamed(session, data.shot, example)
      const takes = items.filter((item) => item.kind === 'take' && item.for.shot === entry.shot.id).sort((a, b) => a.createdAt - b.createdAt)
      const from = data.take === undefined ? takes.find((item) => item.id === entry.shot.chosenTake) : takes[data.take - 1]
      if (!from) throw new Teach(data.take === undefined ? `Shot ${entry.number} has no take to finish yet.` : `Shot ${entry.number} has no take ${data.take}; it has ${takes.length}.`, `read_shot(shot=${entry.number})`)
      if (from.state !== 'ready') throw new Teach(`That take of shot ${entry.number} is not finished yet.`, `read_shot(shot=${entry.number})`)
      await service().finish(sessionId, { take: from.id, op: FINISH_OPS[data.op]! }, actor())
      record('finish_take', `Finishing shot ${entry.number}`, data.op)
      return { output: { ok: true, queued: true, shot: entry.number, brief: `Queued ${data.op} for shot ${entry.number}. It makes a new take beside the first.` } }
    },
  })

  tool({
    name: 'stitch_film', input: v.strictObject({
      within: v.optional(v.picklist(['cut', 'dissolve'])), between: v.optional(v.picklist(['cut', 'dissolve', 'dip'])), frames: v.optional(v.pipe(v.number(), v.integer(), v.minValue(6), v.maxValue(48))),
    }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const driven = drivenAnswer(context)
      if (driven) return driven
      // with checks on, a film is cut only from takes that passed: an unchecked or failed chosen take is looked at or remade first
      const { session, items } = await load()
      for (const entry of checksOf(session) ? shotsInOrder(session) : []) {
        const chosen = entry.shot.chosenTake ? items.find((item) => item.id === entry.shot.chosenTake && item.state === 'ready') : undefined
        if (!chosen) continue
        if (needsLook(chosen)) throw new Teach(`Shot ${entry.number}'s take has not been looked at: judge it before the film.`, `look(shot=${entry.number}, what="take") then judge(shot=${entry.number}, what="take", ok=true|false, problems=["..."], ends="...")`)
        if (chosen.check && !chosen.check.ok) throw new Teach(`Shot ${entry.number}'s take failed its check (${chosen.check.problems[0] ?? 'no reason given'}): render it again before the film.`, `render(shots=[${entry.number}])`)
      }
      const film = { ...data.within ? { within: data.within } : {}, ...data.between ? { between: data.between } : {}, ...data.frames ? { overlapFrames: data.frames } : {} }
      const item = await service().stitch(sessionId, Object.keys(film).length ? film : undefined, actor())
      const skipped = ((item.recipe as { skipped?: unknown } | null)?.skipped as string[] | undefined) ?? []
      record('stitch_film', 'Stitching the film', skipped.length ? `${skipped.length} shots have no take yet` : null)
      return {
        output: {
          ok: true, queued: true, ...skipped.length ? { left_out: `${skipped.length} shots have no take yet` } : {},
          brief: 'The chosen takes are being stitched into one film in story order; the user watches it in the Film view.',
        },
      }
    },
  })

  tool({
    name: 'loras', input: v.strictObject({ kind: v.optional(v.picklist(['picture', 'video'])), engine: schema.text }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const { session, adultContent } = await load()
      const listed = (one: InstalledLora) => ({ name: one.name, title: one.title, ...one.triggers.length ? { trigger_words: one.triggers } : {}, ...one.adult !== undefined ? { adult: one.adult } : {}, ...one.task ? { made_for: one.task } : {} })
      // a shot's picture LoRAs run on the edit engine (its scene drawings are edits); `engine` lists another image engine's (an entity
      // drawn on FLUX.1 [dev] takes FLUX.1 LoRAs), by id, name or short name
      const images = engineRegistry(context.catalog).image
      const asked = data.engine === undefined ? null : images.find((one) => key(one.id) === key(data.engine!) || key(one.label) === key(data.engine!) || key(one.short ?? '') === key(data.engine!))?.id
      if (data.engine !== undefined && !asked) throw new Teach(`There is no image engine "${data.engine}". The engines: ${images.map((one) => `"${one.id}"`).join(', ')}.`, 'loras(kind="picture", engine="flux1-dev")')
      const engine = asked ?? pictureLoraEngine(session)
      const picture = data.kind === 'video' ? null : await installedPictureLoras(engine)
      const video = data.kind === 'picture' ? null : await installedVideoLoras()
      const adult = session.settings.adultLoras
      record('loras', 'Looked at the installed LoRAs', [picture && `${picture.length} picture`, video && `${video.length} video`].filter(Boolean).join(', '))
      return {
        output: {
          ok: true, ...picture ? { picture_engine: engine, picture: picture.map(listed) } : {}, ...video ? { video: video.map(listed) } : {},
          adult_content: adultContent === true,
          ...adult && (adult.picture.length || adult.video.length) ? { adult_loras: { picture: loraWords(adult.picture), video: loraWords(adult.video) } } : {},
          brief: adultContent
            ? 'Put one on a shot with set_shot(picture_loras=[...], video_loras=[...]); adult_loras sets the ones every bare picture and take uses; scout_models finds more.'
            : 'Put one on a shot with set_shot(picture_loras=[...], video_loras=[...]); scout_models finds more. This workspace\'s NSFW setting is off: adult LoRAs are hidden and never used.',
        },
      }
    },
  })

  const loraList = v.optional(v.array(v.strictObject({ name: schema.reqName, strength: v.optional(v.pipe(v.number(), v.minValue(LORA_RANGE.min), v.maxValue(LORA_RANGE.max))) })))
  tool({
    name: 'adult_loras', input: v.strictObject({ entity: schema.name, picture: loraList, video: loraList, bare_engine: schema.text, bare_model: schema.text }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'adult_loras(entity="Lena", picture=[{name:"B!G BODY", strength:0.9}])'
      const { session, adultContent } = await load()
      if (!adultContent) throw new Teach('This workspace\'s NSFW setting is off, so adult LoRAs are never used and nobody is drawn bare. Tell the user to switch NSFW on for this workspace (the workspace menu at the top left, or Settings in the toolbar) if they want adult content.', 'hand_over(note="...")')
      const now = session.settings.adultLoras ?? { picture: [], video: [] }
      // one character's own body LoRAs (a woman's, a man's): theirs alone, used on every picture showing them bare
      const who = data.entity !== undefined ? entityNamed(session, data.entity, ['character'], example) : null
      if (who && data.video !== undefined) throw new Teach(`Video LoRAs are the script's, not one character's: give video without entity.`, 'adult_loras(video=[{name:"HMNSFW", strength:0.8}])')
      const characters = session.entities.filter((one) => one.kind === 'character' && one.adultLoras?.length)
      const listing = () => ({
        picture: loraWords(now.picture), video: loraWords(now.video),
        ...characters.length ? { characters: Object.fromEntries(characters.map((one) => [one.name, loraWords(one.adultLoras)])) } : {},
      })
      // the adult model bare references are drawn on: an engine and one of its installed models by name ("none" clears it)
      if (data.bare_engine !== undefined || data.bare_model !== undefined) {
        const engine = (data.bare_engine ?? bareOn(session).engine).trim()
        if (/^(none|off|no|clear)$/i.test(engine)) {
          await apply([{ type: 'settings', patch: { pictures: { bare: null } } }], example)
          return { output: { ok: true, bare_references: 'on the drawing engine', brief: 'Bare references are drawn on the drawing engine again.' } }
        }
        const { imageModelCatalog } = await import('~/server/image-inference/catalog')
        const catalog = await imageModelCatalog(engine).catch(() => null)
        if (!catalog) throw new Teach(`There is no image engine "${engine}".`, 'adult_loras(bare_engine="krea2", bare_model="LUSTIFY")')
        const wanted = key(data.bare_model ?? '')
        const words = wanted.split(/[^a-z0-9!]+/).filter((word) => word.length > 1)
        const found = !wanted ? null : catalog.models.find((one) => key(one.name) === wanted || key(one.title) === wanted)
          ?? (() => { const hits = catalog.models.filter((one) => words.every((word) => `${key(one.name)} ${key(one.title)}`.includes(word))); return hits.length === 1 ? hits[0] : null })()
        if (wanted && !found) throw new Teach(`No installed ${engine} model is called "${data.bare_model}". Its models: ${catalog.models.slice(0, 15).map((one) => `"${one.title || one.name}"`).join(', ')}.`, `adult_loras(bare_engine="${engine}", bare_model="...")`)
        await apply([{ type: 'settings', patch: { pictures: { bare: withJobChange(jobSetups(session).bare, { engine, model: found?.name ?? null }) } } }], example)
        record('adult_loras', 'Set the model bare references are drawn on', `${engine}${found ? ` · ${found.title || found.name}` : ''}`)
        return { output: { ok: true, bare_references: `${engine}${found ? ` · ${found.title || found.name}` : ' (its default model)'}`, brief: 'Bare references (their fronts) are drawn on this model from now on; redraw the ones you want on it. Turned views and scene drawings stay on the edit engine.' } }
      }
      if (data.picture === undefined && data.video === undefined) {
        return { output: { ok: true, ...listing(), brief: now.picture.length || now.video.length || characters.length ? 'These are the adult LoRAs bare pictures and takes run with.' : 'No adult LoRAs are set.' } }
      }
      const picture = data.picture ? loraChoices(await installedPictureLoras(pictureLoraEngine(session)), data.picture, 'picture', example) : null
      // a LoRA made for one position or act would put it in every bare picture, the references included: it belongs on its shots
      const positional = (picture ?? []).filter((lora) => POSITION_WORDS.test(lora.name))
      if (positional.length) {
        throw new Teach(`${positional.map((lora) => `"${lora.name}"`).join(' and ')} ${positional.length > 1 ? 'are' : 'is'} made for one position or act, so as an adult picture LoRA it would pose every bare picture, the references too. Keep adult LoRAs to what every bare picture of them needs (a body or anatomy LoRA), and put this one on the shots that show it with set_shot(picture_loras=[...]).`, example)
      }
      if (who) {
        await apply([{ type: 'entity.update', id: who.id, patch: { adultLoras: picture ?? [] } }], example)
        record('adult_loras', `Set ${who.name}'s adult LoRAs`, loraWords(picture ?? []).join(', ') || 'none')
        return { output: { ok: true, entity: who.name, picture: loraWords(picture ?? []), brief: `Every picture showing ${who.name} bare now runs with these (with the script's own), their trigger words first.` } }
      }
      const video = data.video ? loraChoices(await installedVideoLoras(), data.video, 'video', example) : now.video
      // a body LoRA made for one sex set for everyone, in a script where a woman and a man are both drawn bare: it belongs on one of them
      const sexes = new Set(session.entities.filter((one) => one.kind === 'character').map((one) => cardSex(one.card)).filter(Boolean))
      const onesided = sexes.size > 1 ? (picture ?? []).filter((lora) => WOMANS_BODY.test(lora.name) || MANS_BODY.test(lora.name)) : []
      if (onesided.length) {
        throw new Teach(`${onesided.map((lora) => `"${lora.name}"`).join(' and ')} ${onesided.length > 1 ? 'look' : 'looks'} made for ${WOMANS_BODY.test(onesided[0]!.name) ? 'a woman' : 'a man'}'s body, and this script has a woman and a man bare: set it on that character instead, with entity.`, 'adult_loras(entity="Lena", picture=[{name:"B!G BODY", strength:0.9}])')
      }
      await apply([{ type: 'settings', patch: { adultLoras: { picture: picture ?? now.picture, video } } }], example)
      record('adult_loras', 'Set the adult LoRAs', [...loraWords(picture ?? now.picture), ...loraWords(video)].join(', ') || 'none')
      return {
        output: {
          ok: true, picture: loraWords(picture ?? now.picture), video: loraWords(video),
          brief: 'Every bare picture and every take that shows anyone bare now runs with these, their trigger words first; each character\'s own and the shots\' own come on top.',
        },
      }
    },
  })

  tool({
    name: 'set_engines', input: v.strictObject({ entity: schema.name, job: v.picklist(['draw', 'edit', 'bare', 'video']), engine: schema.text, model: schema.text, frames_model: schema.text, references_model: schema.text, preset: schema.text, canvas: schema.text, loras: v.optional(v.array(v.union([schema.reqName, v.strictObject({ name: schema.reqName, strength: v.optional(v.pipe(v.number(), v.minValue(LORA_RANGE.min), v.maxValue(LORA_RANGE.max))) })]))) }),
    run: async ({ data }): Promise<AgentToolResult> => {
      const example = 'set_engines(job="bare", engine="krea2", model="LUSTIFY")'
      const { session, presets } = await load()
      if (data.job === 'video') {
        const sample = 'set_engines(job="video", preset="final", canvas="16:9 full", frames_model="PinkCherry", references_model="10eros", loras=[{name:"HMNSFW", strength:0.9}])'
        if (data.entity !== undefined) throw new Teach('The video setup belongs to the script, not to an entity.', sample)
        if (data.preset === undefined && data.canvas === undefined && data.frames_model === undefined && data.references_model === undefined && data.loras === undefined) throw new Teach('Nothing to change: give a preset, a canvas, a frames_model, a references_model or loras.', sample)
        const patch: Record<string, unknown> = {}
        if (data.canvas !== undefined) {
          const found = canvasFrom(data.canvas)
          if ('error' in found) throw new Teach(found.error, sample)
          patch.canvas = found.canvas
        }
        if (data.preset !== undefined) {
          const wanted = key(data.preset)
          const hit = presets.find((one) => key(one.id) === wanted || key(one.label) === wanted)
          if (!hit) throw new Teach(`No video preset is called "${data.preset}". The presets: ${presets.map((one) => `"${one.id}" (${one.label})`).join(', ') || 'none'}.`, sample)
          patch.preset = hit.id
        }
        const checkpoints = (data.frames_model !== undefined || data.references_model !== undefined)
          ? (await (await import('~/server/video/h3-options')).h3Options()).checkpoints.filter((one) => one.installed)
          : []
        const pick = (wanted: string, family: 'frames' | 'references'): string | null => {
          if (/^(none|default|clear)$/i.test(wanted.trim())) return null
          const text = key(wanted)
          const words = text.split(/[^a-z0-9!]+/).filter((word) => word.length > 1)
          const hay = (one: { name: string; title: string }) => `${key(one.name)} ${key(one.title)}`
          const found = checkpoints.find((one) => key(one.name) === text || key(one.title) === text)
            ?? (() => { const hits = checkpoints.filter((one) => words.length > 0 && words.every((word) => hay(one).includes(word))); return hits.length === 1 ? hits[0] : null })()
          const other = family === 'frames' ? 'references' : 'frames'
          if (!found) throw new Teach(`No installed ${family} checkpoint is called "${wanted}". Its ${family} checkpoints: ${checkpoints.filter((one) => one.task === family).map((one) => `"${one.title || one.name}"`).join(', ') || 'none'}.`, sample)
          if (found.task === other) throw new Teach(`"${found.title || found.name}" is a ${other} checkpoint, not a ${family} one.`, sample)
          return found.name
        }
        const now = session.settings.video ?? { frames: null, references: null, loras: [] }
        const frames = data.frames_model === undefined ? now.frames : pick(data.frames_model, 'frames')
        const references = data.references_model === undefined ? now.references : pick(data.references_model, 'references')
        const wantedLoras = (data.loras ?? []).map((one) => typeof one === 'string' ? { name: one } : one)
        // a strength the call omits stays null: the LoRA follows its page
        const loras = data.loras === undefined ? now.loras : loraChoices(await installedVideoLoras(), wantedLoras, 'video', sample).map((one, at) => ({ name: one.name, strength: wantedLoras[at]!.strength ?? null }))
        // the sound pass and the take sampling the user set stay as they are
        await apply([{ type: 'settings', patch: { ...patch, video: { ...now, frames, references, loras } } }], sample)
        const next = (await load()).session
        const effective = next.settings.video ?? { frames: null, references: null, loras: [] }
        const label = presets.find((one) => one.id === next.settings.preset)?.label ?? next.settings.preset
        const { width, height } = next.settings.canvas
        const canvasWords = `${width}×${height}${canvasName(next.settings.canvas) ? ` (${canvasName(next.settings.canvas)})` : ''}`
        const steps = next.settings.video?.steps ?? presets.find((one) => one.id === next.settings.preset)?.steps ?? null
        const words = `${label}${steps ? ` (${steps} steps)` : ''} · canvas ${canvasWords} · frames ${effective.frames ?? 'preset\'s'} · references ${effective.references ?? 'preset\'s'}${effective.loras.length ? ` · ${effective.loras.map((one) => `${one.name} ${one.strength ?? 'page'}`).join(', ')}` : ''}`
        record('set_engines', 'Set the video setup', words)
        return {
          output: {
            ok: true, job: 'video', preset: label, canvas: canvasWords, frames_model: effective.frames ?? 'the preset\'s', references_model: effective.references ?? 'the preset\'s', loras: effective.loras.map((one) => `${one.name} ${one.strength ?? 'page'}`),
            brief: `Takes now render on ${words}. Takes already made are out of date and stay as they are until rendered again${patch.canvas ? '; drawings and scene drawings made at the old canvas too' : ''}.`,
          },
        }
      }
      const who = data.entity !== undefined ? entityNamed(session, data.entity, undefined, example) : null
      if (who && data.job === 'bare' && who.kind !== 'character') throw new Teach(`${who.name} is a ${who.kind}: only a character is drawn bare.`, 'set_engines(entity="Lena", job="bare", engine="krea2")')
      if (data.engine === undefined && data.model === undefined && data.loras === undefined) throw new Teach('Nothing to change: give an engine, a model or loras.', example)
      // an installed image engine, by id, name or short name
      const images = engineRegistry(context.catalog).image
      const engine = data.engine === undefined ? null : images.find((one) => key(one.id) === key(data.engine!) || key(one.label) === key(data.engine!) || key(one.short ?? '') === key(data.engine!))?.id
      if (data.engine !== undefined && !engine) throw new Teach(`There is no image engine "${data.engine}". The engines: ${images.map((one) => `"${one.id}"`).join(', ')}.`, example)
      const current = (who ? entitySetups(who) : jobSetups(session))[data.job] ?? null
      const effective: EngineChoice = data.job === 'draw' ? drawOn(session, who) : data.job === 'edit' ? editOn(session, who) : bareOn(session, who)
      const target = engine ?? effective.engine
      // a model of that engine, loosely by title or file name
      let model: string | null | undefined
      if (data.model !== undefined) {
        if (/^(none|default|clear)$/i.test(data.model.trim())) model = null
        else {
          const { imageModelCatalog } = await import('~/server/image-inference/catalog')
          const catalog = await imageModelCatalog(target).catch(() => null)
          if (!catalog) throw new Teach(`There is no image engine "${target}".`, example)
          const wanted = key(data.model)
          const words = wanted.split(/[^a-z0-9!]+/).filter((word) => word.length > 1)
          const found = catalog.models.find((one) => key(one.name) === wanted || key(one.title) === wanted)
            ?? (() => { const hits = catalog.models.filter((one) => words.every((word) => `${key(one.name)} ${key(one.title)}`.includes(word))); return hits.length === 1 ? hits[0] : null })()
          if (!found) throw new Teach(`No installed ${target} model is called "${data.model}". Its models: ${catalog.models.slice(0, 15).map((one) => `"${one.title || one.name}"`).join(', ')}.`, `set_engines(job="${data.job}", engine="${target}", model="...")`)
          model = found.name
        }
      }
      const picked = data.loras === undefined ? undefined : loraChoices(await installedPictureLoras(target), data.loras.map((one) => typeof one === 'string' ? { name: one } : one), 'picture', example)
      // the change lands on one level's own setup for the job (the script's, or the entity's over it); another engine starts its model and LoRAs over unless given
      const change = { ...engine ? { engine } : {}, ...model !== undefined ? { model } : {}, ...picked !== undefined ? { loras: picked } : {} }
      const own = withJobChange(current, change)
      if (who) await apply([{ type: 'entity.update', id: who.id, patch: { pictures: { [data.job]: own } } }], example)
      else await apply([{ type: 'settings', patch: { pictures: { [data.job]: own } } }], example)
      const next = (await load()).session
      const nextWho = who ? next.entities.find((one) => one.id === who.id) ?? who : null
      const now = data.job === 'draw' ? drawOn(next, nextWho) : data.job === 'edit' ? editOn(next, nextWho) : bareOn(next, nextWho)
      const words = `${now.engine}${now.model ? ` · ${now.model}` : ''}${now.loras.length ? ` · ${loraWords(now.loras).join(', ')}` : ''}`
      record('set_engines', `Set the ${data.job} engine${who ? ` of ${who.name}` : ''}`, words)
      return {
        output: {
          ok: true, job: data.job, ...who ? { entity: who.name } : {}, engine: now.engine, model: now.model, loras: loraWords(now.loras),
          brief: `${who ? `${who.name}'s` : 'The script\'s'} ${data.job === 'draw' ? 'first drawings' : data.job === 'edit' ? 'edits and scene drawings' : 'bare references'} now run on ${words}. Pictures already drawn stay as they are; redraw the ones you want on it.`,
        },
      }
    },
  })

  // the model scout's search and install (src/server/scout/), worded by this toolset's doc and offered by its catalog entry
  for (const scout of videoScoutTools(context, (tool) => describe(tool))) useConfiguredTool(context, 'video-scripts-make', scout)
}
