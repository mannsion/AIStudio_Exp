import { queryOptions } from '@tanstack/react-query'
import type { AgentFocus } from '~/lib/agents/focus'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '~/lib/events/resources'
import { applying } from '~/lib/query-scope'
import { withTabSession } from '~/lib/session/tab-session'
import { pictureRefsSchema } from '~/plugins/video/contracts/pictures'
import { mediaData, mediaUploadUrl, mediaUrl, SCRATCH_ROOT, scratchFolder, takeClip, takeFileUrl, type TakeFileKind } from '~/plugins/video/scratch/contracts/storage'
import { H3_RECIPE_IDS, type CheckpointState, type MediaItem, type ScratchChange, type ScratchMode, type ScratchSession, type ScratchSummary, type ScratchTake, type ScratchView, type H3RecipeId } from '~/plugins/video/scratch/contracts/types'
import type { H3TestSendOptions } from '~/lib/plugins/capabilities/video-h3test'
import { createVideoValidation, scratchIdSchema } from '~/plugins/video/scratch/contracts/validation'
import { PLACE_ROLES, type PlaceRole } from '~/plugins/video/scratch/contracts/targets'
import type { PlaceOptions } from '~/plugins/video/scratch/domain/place'
import type { ScriptLayout } from '~/plugins/video/scratch/domain/script'

/** Server functions and queries for Video › Scratch (src/plugins/video/scratch/server/): each validates its input and calls the one ScratchService Bit's tools share. */
const policies = async () => (await import('~/server/policies/store')).readPolicies()
const validation = async () => createVideoValidation(await policies())
const service = async () => (await import('~/plugins/video/scratch/server/instance')).scratchService

const sessionRequest = v.strictObject({ sessionId: scratchIdSchema })
const takeRequest = v.strictObject({ sessionId: scratchIdSchema, takeId: scratchIdSchema })

// ---- Sessions ----------------------------------------------------------------------------

export const listScratch = createServerFn({ method: 'GET' }).handler(async (): Promise<ScratchSummary[]> => (await service()).list())

/** A finished video of Scratch as Video › Library lists it: a row's chosen take, or a stitched string. */
export type ScratchLibraryItem = {
  kind: 'take' | 'stitch'
  sessionId: string
  sessionName: string
  /** The take's id, or the stitched video's media id. */
  id: string
  /** A take: its row's place in the string (from 1) and its number in the session. */
  row: number | null
  number: number | null
  width: number | null
  height: number | null
  seconds: number | null
  createdAt: number
  /** A take has its poster (its first frame); a stitched string may have a thumbnail. */
  poster: boolean
  /** The file's place in the workspace. */
  path: string
  /** Changes when the take is made again (its files' cache key). */
  version: number | null
}

/** Video › Library's Scratch half: every session's stitched strings and its rows' chosen takes (finished ones), newest first. */
export const listScratchLibrary = createServerFn({ method: 'GET' }).handler(async (): Promise<ScratchLibraryItem[]> => {
  const scratch = await service()
  const items: ScratchLibraryItem[] = []
  for (const summary of await scratch.list()) {
    const view = await scratch.view(summary.id).catch(() => null)
    if (!view) continue
    const { session } = view
    const takes = new Map(view.takes.map((take) => [take.id, take]))
    session.rows.forEach((row, index) => {
      const take = row.chosenTakeId ? takes.get(row.chosenTakeId) : undefined
      if (take?.state !== 'ready') return
      items.push({
        kind: 'take', sessionId: session.id, sessionName: session.name, id: take.id, row: index + 1, number: take.number,
        width: take.clip.width, height: take.clip.height, seconds: take.seconds, createdAt: take.timings.finishedAt ?? take.createdAt,
        poster: take.files.poster, path: takeClip(session.id, take.id), version: take.timings.finishedAt,
      })
    })
    for (const item of view.media) {
      if (item.origin.by !== 'stitch' || item.state !== 'ready' || !item.file) continue
      items.push({
        kind: 'stitch', sessionId: session.id, sessionName: session.name, id: item.id, row: null, number: null,
        width: item.file.width, height: item.file.height, seconds: item.file.seconds, createdAt: item.createdAt,
        poster: true, path: mediaData(session.id, item.id, item.file.ext), version: null,
      })
    }
  }
  return items.sort((a, b) => b.createdAt - a.createdAt)
})

/** The page's data: the session, its bin, its takes and the runs in progress (work a restart left half done is marked failed first). */
export const getScratch = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<ScratchView | null> => {
    const view = await (await service()).view(data.sessionId)
    // a page reading a session whose loop is on makes sure it is being driven (after a restart, a reload, a lost event)
    if (view?.run?.on) void import('~/plugins/video/scratch/server/h3run').then((driver) => driver.ensureRun(data.sessionId)).catch((error) => console.warn('[h3run] could not start the loop driver:', error))
    return view
  })

/** A new session with the starting values, or a copy of `from`'s setup, words and the media its draft uses. */
export const createScratch = createServerFn({ method: 'POST' })
  .validator(async (value: { name?: string; from?: string; kind?: 'string' | 'test' }) => v.parse((await validation()).create, value))
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).create(data))

/** Stops the session's work and Bit's turn, then deletes it. */
export const deleteScratch = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }) => {
    await (await service()).remove(data.sessionId)
    return { ok: true as const }
  })

/** One change to the session (domain/changes.ts); `expectedRevision` refuses a write over a newer session. */
export const changeScratch = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; change: ScratchChange; expectedRevision?: number }) => {
    const { change } = await validation()
    return v.parse(v.strictObject({ sessionId: scratchIdSchema, change, expectedRevision: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))) }), value)
  })
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).change(data.sessionId, data.change, data.expectedRevision))

/** The session's script laid out on its rows (the Script dialog's Lay out; Bit's apply_script does the same): nothing renders. */
export const applyScratchScript = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<{ session: ScratchSession; layout: ScriptLayout }> => (await service()).applyScript(data.sessionId))

// ---- Media -------------------------------------------------------------------------------

/** Pictures of the app (a drop, "Add from imports") copied into the bin by their refs, each keeping its metadata. */
export const importScratchPictures = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; pictures: { source: string; ref: string }[] }) => v.parse(v.strictObject({ sessionId: scratchIdSchema, pictures: pictureRefsSchema }), value))
  .handler(async ({ data }): Promise<MediaItem[]> => (await service()).importPictures(data.sessionId, data.pictures))

/** Send to H3Test: a new H3Test session holding pictures of the app (by their refs) as its first video's references (server/h3test-capability.ts). */
export const sendPicturesToH3Test = createServerFn({ method: 'POST' })
  .validator((value: { pictures: { ref: { source: string; ref: string }; label: string }[]; name: string; options?: H3TestSendOptions }) => v.parse(v.strictObject({
    pictures: v.pipe(v.array(v.strictObject({ ref: v.strictObject({ source: v.pipe(v.string(), v.minLength(1), v.maxLength(80)), ref: v.pipe(v.string(), v.minLength(1), v.maxLength(400)) }), label: v.pipe(v.string(), v.maxLength(200)) })), v.minLength(1), v.maxLength(200)),
    name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(200)),
    options: v.optional(v.strictObject({
      layout: v.optional(v.picklist(['videos', 'references'])), auto: v.optional(v.boolean()), mode: v.optional(v.picklist(['fresh', 'continue'])),
      instructions: v.optional(v.pipe(v.string(), v.maxLength(8000))), recipe: v.optional(v.picklist(H3_RECIPE_IDS)),
      loras: v.optional(v.pipe(v.array(v.strictObject({ name: v.pipe(v.string(), v.minLength(1), v.maxLength(400)), strength: v.nullable(v.pipe(v.number(), v.minValue(-4), v.maxValue(4))) })), v.maxLength(8))),
      seconds: v.optional(v.pipe(v.number(), v.minValue(4), v.maxValue(15))), aspect: v.optional(v.pipe(v.string(), v.maxLength(10))),
    })),
  }), value))
  .handler(async ({ data }): Promise<{ sessionId: string }> => {
    const [{ createVideoH3TestServer }, scratch] = await Promise.all([import('~/plugins/video/server/h3test-capability'), service()])
    return createVideoH3TestServer(scratch).send(data.pictures, data.name, data.options)
  })

/** Draws pictures with the session's picture look (`pose`: Krea 2's OpenPose control); returns their running records at once. */
export const makeScratchPicture = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string } & Record<string, unknown>) => {
    const { makePicture } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, ...makePicture.entries }), value)
  })
  .handler(async ({ data }): Promise<MediaItem[]> => {
    const { sessionId, ...input } = data
    return (await service()).makePicture(sessionId, input as Parameters<Awaited<ReturnType<typeof service>>['makePicture']>[1])
  })

/** A song with MiniMax Music 3 and the session's music setup, queued into the bin as an audio item (it finishes on its own). */
export const makeScratchMusic = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; caption: string; lyrics: string; seconds: number; seed?: number | null; label?: string }) => {
    const { makeMusic } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, ...makeMusic.entries }), value)
  })
  .handler(async ({ data }): Promise<MediaItem> => {
    const { sessionId, ...input } = data
    return (await service()).makeMusic(sessionId, input)
  })

/** An instruction edit of a picture with the session's edit look. */
export const editScratchPicture = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string } & Record<string, unknown>) => {
    const { editPicture } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, ...editPicture.entries }), value)
  })
  .handler(async ({ data }): Promise<MediaItem> => {
    const { sessionId, ...input } = data
    return (await service()).editPicture(sessionId, input)
  })

/** A frame of a finished take as a picture (`at` seconds or 'last'). */
export const extractScratchFrame = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; take: string; at: number | 'last' }) => {
    const { extractFrame } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, ...extractFrame.entries }), value)
  })
  .handler(async ({ data }): Promise<MediaItem> => (await service()).extractFrame(data.sessionId, { take: data.take, at: data.at }))

/** H3Test: a finished video as a Look reference video of a video, placed once it is cut. */
export const takeScratchAsReference = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; rowId: string; takeId: string }) => {
    return v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema, takeId: scratchIdSchema }), value)
  })
  .handler(async ({ data }): Promise<MediaItem> => (await service()).takeAsReference(data.sessionId, data.rowId, data.takeId))

const videoRequest = (value: { sessionId: string; rowId: string }) => v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema }), value)

/** H3Test: a new video continuing another (its last frame as the start, video 1's look), made active. */
export const continueScratchVideo = createServerFn({ method: 'POST' }).validator(videoRequest)
  .handler(async ({ data }) => (await service()).continueVideo(data.sessionId, data.rowId))

/** H3Test: a video's start cut again from the last frame of the video before it. */
export const recutScratchStart = createServerFn({ method: 'POST' }).validator(videoRequest)
  .handler(async ({ data }): Promise<{ audios: number; look: boolean }> => await (await service()).recutStart(data.sessionId, data.rowId))

/** H3Test: a video's Look reference cut again from video 1's active take. */
export const recutScratchLook = createServerFn({ method: 'POST' }).validator(videoRequest)
  .handler(async ({ data }): Promise<void> => { await (await service()).recutLook(data.sessionId, data.rowId) })

/** A piece of a finished take as a video. */
export const cutScratchClip = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; take: string; from: number; to: number }) => {
    const { cutClip } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, ...cutClip.entries }), value)
  })
  .handler(async ({ data }): Promise<MediaItem> => (await service()).cutClip(data.sessionId, { take: data.take, from: data.from, to: data.to }))

export const renameScratchMedia = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; mediaId: string; label: string }) => v.parse(v.strictObject({ ...sessionRequest.entries, mediaId: scratchIdSchema, label: (await validation()).label }), value))
  .handler(async ({ data }): Promise<MediaItem> => (await service()).renameMedia(data.sessionId, data.mediaId, data.label))

const placeOptions = v.optional(v.partial(v.strictObject({
  at: v.pipe(v.number(), v.minValue(0), v.maxValue(15)), name: v.pipe(v.string(), v.maxLength(200)), notes: v.pipe(v.string(), v.maxLength(4000)),
  use: v.pipe(v.string(), v.maxLength(40)), audio: v.boolean(), speaker: v.nullable(v.pipe(v.string(), v.maxLength(8))), retention: v.pipe(v.string(), v.maxLength(40)),
  index: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(20)),
})))
const placeRole = v.picklist(PLACE_ROLES)

/** A bin item into a row in a role of the string's mode (server/service-types.ts `placeInRow`). */
export const placeScratchInRow = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; rowId: string; media: string; role: PlaceRole; options?: PlaceOptions }) =>
    v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema, media: scratchIdSchema, role: placeRole, options: placeOptions }), value) as { sessionId: string; rowId: string; media: string; role: PlaceRole; options?: PlaceOptions })
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).placeInRow(data.sessionId, data.rowId, { media: data.media, role: data.role, ...(data.options ? { options: data.options } : {}) }))

/** A role (one item of a list, else all of it) out of a row. */
export const unplaceScratchInRow = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; rowId: string; role: PlaceRole; index?: number }) =>
    v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema, role: placeRole, index: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(20))) }), value))
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).unplaceInRow(data.sessionId, data.rowId, { role: data.role, ...(data.index === undefined ? {} : { index: data.index }) }))

/** A row's guide moved to another moment. */
export const retimeScratchGuide = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; rowId: string; index: number; at: number }) =>
    v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema, index: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(20)), at: v.pipe(v.number(), v.minValue(0), v.maxValue(15)) }), value))
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).retimeRowGuide(data.sessionId, data.rowId, { index: data.index, at: data.at }))

/** Refused while the draft uses it, unless `force` (then it leaves the draft too). */
export const deleteScratchMedia = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; mediaId: string; force?: boolean }) => v.parse(v.strictObject({ ...sessionRequest.entries, mediaId: scratchIdSchema, force: v.optional(v.boolean()) }), value))
  .handler(async ({ data }) => {
    await (await service()).deleteMedia(data.sessionId, data.mediaId, data.force)
    return { ok: true as const }
  })

// ---- Takes -------------------------------------------------------------------------------

/** Queues `variations` takes of the draft (each its own seed unless one is fixed); returns them queued. A draft with problems is refused, naming them. */
/** Where the user is on an H3Test page (the selected shot), for Bit's State; kept in memory, never on disk. */
export const setScratchFocus = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; focus: AgentFocus }) => v.parse(v.strictObject({ ...sessionRequest.entries, focus: v.looseObject({}) }), value) as { sessionId: string; focus: AgentFocus })
  .handler(async ({ data }): Promise<void> => { (await import('~/server/agents/focus')).setAgentFocus('video-session', data.sessionId, data.focus) })

export const renderScratch = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; variations?: number; seed?: number | null }) => {
    const { render } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, ...render.entries }), value)
  })
  .handler(async ({ data }): Promise<ScratchTake[]> => (await service()).render(data.sessionId, { variations: data.variations, seed: data.seed }))

/** Queues `variations` takes of one row of the string (row 1 from its picture, a later row continuing the row above's chosen take). A row with problems is refused, naming them. */
export const renderScratchRow = createServerFn({ method: 'POST' })
  .validator(async (value: { sessionId: string; rowId: string; variations?: number; seed?: number | null; recipe?: H3RecipeId }) => {
    const { render } = await validation()
    return v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema, ...render.entries }), value)
  })
  .handler(async ({ data }): Promise<ScratchTake[]> => (await service()).renderRow(data.sessionId, data.rowId, { variations: data.variations, seed: data.seed, ...data.recipe ? { recipe: data.recipe } : {} }))

/** H3Test's Auto run on (rendering with `recipe`) or off; the server drives it from then on, a restart included. */
export const setScratchAuto = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; on: boolean; recipe?: H3RecipeId }) => v.parse(v.strictObject({ ...sessionRequest.entries, on: v.boolean(), recipe: v.optional(v.picklist(H3_RECIPE_IDS)) }), value))
  .handler(async ({ data }) => {
    const { setRunOn } = await import('~/plugins/video/scratch/server/h3run')
    // the loop first, so nothing the stop ends (Bit's turn) can start the next step
    await setRunOn(data.sessionId, data.on, data.recipe ? { recipe: data.recipe } : {})
    if (!data.on) {
      // Stop ends Bit's turn and what waits behind it; a render under way finishes (the loop is off, so nothing follows it)
      const { agentSessions } = await import('~/server/agents/sessions')
      await agentSessions.cancel(`video-scratch:${data.sessionId}`).catch(() => null)
    }
    return { ok: true as const }
  })

/** H3Test: the recipe the page picked is the loop's recipe (saved on its run, made if none yet). */
export const setScratchRunRecipe = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; recipe: H3RecipeId }) => v.parse(v.strictObject({ ...sessionRequest.entries, recipe: v.picklist(H3_RECIPE_IDS) }), value))
  .handler(async ({ data }) => {
    const { setRunRecipe } = await import('~/plugins/video/scratch/server/h3run')
    await setRunRecipe(data.sessionId, data.recipe)
    return { ok: true as const }
  })

/** H3Test: a video and every one after it rendered again, in order (its words kept); Auto switches on. */
export const redoScratchFrom = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; rowId: string; recipe?: H3RecipeId }) => v.parse(v.strictObject({ ...sessionRequest.entries, rowId: scratchIdSchema, recipe: v.optional(v.picklist(H3_RECIPE_IDS)) }), value))
  .handler(async ({ data }) => {
    const [{ replanRunFrom }, view] = await Promise.all([import('~/plugins/video/scratch/server/h3run'), (await service()).view(data.sessionId)])
    const from = view?.session.rows.findIndex((row) => row.id === data.rowId) ?? -1
    if (from < 0) throw new Error('There is no such video.')
    await replanRunFrom(data.sessionId, { from, ...data.recipe ? { recipe: data.recipe } : {} })
    return { ok: true as const }
  })

/** The take a row uses (a finished take of that row). */
export const chooseScratchTake = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; rowId: string; takeId: string }) => v.parse(v.strictObject({ ...takeRequest.entries, rowId: scratchIdSchema }), value))
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).chooseTake(data.sessionId, data.rowId, data.takeId))

/** Stitches every row's chosen take into one video of the bin; returns the running media item. */
export const stitchScratch = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<MediaItem> => (await service()).stitch(data.sessionId))

/** H3Test's Clean sound: the sound pass alone on a finished take, queued as a new take of its video. */
export const cleanScratchSound = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; takeId: string }) => v.parse(takeRequest, value))
  .handler(async ({ data }): Promise<ScratchTake> => (await service()).cleanSound(data.sessionId, data.takeId))

export const cancelScratchTake = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; takeId: string }) => v.parse(takeRequest, value))
  .handler(async ({ data }) => {
    await (await service()).cancelTake(data.sessionId, data.takeId)
    return { ok: true as const }
  })

export const keepScratchTake = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; takeId: string; kept: boolean }) => v.parse(v.strictObject({ ...takeRequest.entries, kept: v.boolean() }), value))
  .handler(async ({ data }): Promise<ScratchTake> => (await service()).keepTake(data.sessionId, data.takeId, data.kept))

/** Deletes a take (its work stops first). */
export const deleteScratchTake = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; takeId: string }) => v.parse(takeRequest, value))
  .handler(async ({ data }) => {
    await (await service()).deleteTake(data.sessionId, data.takeId)
    return { ok: true as const }
  })

/** The take's parts, words and tuning back into the draft and the session's video setup. */
export const reuseScratchTake = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; takeId: string }) => v.parse(takeRequest, value))
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).reuseTake(data.sessionId, data.takeId))

/** The draft continues this take: its last frames (and sound, with `audio`) open the next clip. */
export const continueScratchTake = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string; takeId: string; audio: boolean }) => v.parse(v.strictObject({ ...takeRequest.entries, audio: v.boolean() }), value))
  .handler(async ({ data }): Promise<ScratchSession> => (await service()).continueFrom(data.sessionId, data.takeId, data.audio))

/**
 * Stop all, for one session: its Auto run off (H3Test's, kept by the server), Bit's turn and the requests waiting behind it ended
 * (his script writer with it), and every queued and running take, picture and stitch of the session cancelled (`cancelSession`).
 * Answers how many jobs it cancelled. Scratch's Auto is the page's: the page switches it off itself.
 */
export const stopScratchAll = createServerFn({ method: 'POST' })
  .validator((value: { sessionId: string }) => v.parse(sessionRequest, value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const scratch = await service()
    const view = await scratch.view(data.sessionId)
    // the loop first, so nothing the stop ends can start its next step
    if (view?.run?.on) {
      const { setRunOn } = await import('~/plugins/video/scratch/server/h3run')
      await setRunOn(data.sessionId, false)
    }
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.cancel(`video-scratch:${data.sessionId}`).catch(() => null)
    const { scratchJobs } = await import('~/plugins/video/scratch/server/jobs')
    return { cancelled: await scratchJobs.cancelSession(data.sessionId) }
  })

/** Stops one session's running work, or all of the workspace's (also the plugin's cleanup when it is disabled). */
export const cancelVideoWork = createServerFn({ method: 'POST' })
  .validator((value: { sessionId?: string } | undefined) => v.parse(v.optional(v.strictObject({ sessionId: v.optional(scratchIdSchema) })), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const scratch = await service()
    const { scratchJobs } = await import('~/plugins/video/scratch/server/jobs')
    const before = scratchJobs.list(data?.sessionId).filter((job) => job.running).length
    await scratch.cancelAll(data?.sessionId)
    return { cancelled: before }
  })

// ---- Options -----------------------------------------------------------------------------

/** H3's modes with their files' download state. */
export const getScratchModes = createServerFn({ method: 'POST' })
  .validator((value: { start: string | null }) => v.parse(v.strictObject({ start: v.nullable(v.pipe(v.string(), v.maxLength(80))) }), value))
  .handler(async ({ data }): Promise<ScratchMode[]> => (await service()).modes(data.start))
/** Installed H3 LoRAs, the style embeddings and the extra H3 checkpoints (Civitai and Hub models beside the modes' own). */
export const getScratchVideoOptions = createServerFn({ method: 'POST' }).handler(async () => (await service()).videoOptions())
/** Installed MiniMax Music 3 checkpoints, the engine's own, its sampling and song lengths. */
export const getScratchMusicOptions = createServerFn({ method: 'POST' }).handler(async () => (await service()).musicOptions())
/** Readies an H3 checkpoint to run: starts its INT8 ConvRot copy when it needs one (once) and says where it stands. */
export const prepareScratchCheckpoint = createServerFn({ method: 'POST' })
  .validator(async (value: { name: string }) => v.parse(v.strictObject({ name: (await validation()).checkpointName }), value))
  .handler(async ({ data }): Promise<CheckpointState> => (await service()).prepareCheckpoint(data.name))
/** An image engine's installed models and LoRAs for the picture and edit looks. */
export const getScratchLookOptions = createServerFn({ method: 'POST' })
  .validator((value: { engine: string }) => v.parse(v.strictObject({ engine: v.pipe(v.string(), v.minLength(1), v.maxLength(80)) }), value))
  .handler(async ({ data }) => (await service()).lookOptions(data.engine))

// ---- Files -------------------------------------------------------------------------------

/** Uploads files into the session's bin (one multipart request; the server makes each a media item). */
export async function uploadScratchFiles(sessionId: string, files: readonly File[]): Promise<MediaItem[]> {
  const form = new FormData()
  for (const file of files) form.append('file', file, file.name)
  const response = await fetch(withTabSession(mediaUploadUrl(sessionId)), { method: 'POST', body: form })
  if (!response.ok) throw new Error(await response.text() || `The upload failed (${response.status}).`)
  return await response.json() as MediaItem[]
}

/** A media item's file (`thumb`: its poster or thumbnail) as this tab fetches it. */
export const scratchMediaSrc = (sessionId: string, mediaId: string, options: { thumb?: boolean; download?: boolean; version?: number } = {}) => withTabSession(mediaUrl(sessionId, mediaId, options))
/** A take's clip, poster, last frame or contact sheet as this tab fetches it. */
export const scratchTakeSrc = (sessionId: string, takeId: string, file: TakeFileKind, options: { download?: boolean; version?: number } = {}) => withTabSession(takeFileUrl(sessionId, takeId, file, options))

// ---- Queries -----------------------------------------------------------------------------

export const scratchListQuery = () => queryOptions({
  queryKey: ['video-scratch-list'], queryFn: () => listScratch(), meta: { reads: [resources.files('workspace', `${SCRATCH_ROOT}/`)] },
})

/** Video › Library's Scratch half (see listScratchLibrary). */
export const scratchLibraryQuery = () => queryOptions({
  queryKey: ['video-scratch-library'], queryFn: () => listScratchLibrary(), meta: { reads: [resources.files('workspace', `${SCRATCH_ROOT}/`)] },
})

/**
 * A run event for one of the session's takes or media brings its live progress into the view's `jobs`; every other event is not
 * patched (undefined), so the view refetches (a finished run writes its documents, whose file events do).
 */
const applyRun = applying<ScratchView | null | undefined>((data, event) => {
  if (event.topic !== 'image.run' || !data) return undefined
  const job = event.payload
  const own = data.takes.some((item) => item.id === job.ownerId) || data.media.some((item) => item.id === job.ownerId)
  if (!own) return data
  const others = data.jobs.filter((item) => item.ownerId !== job.ownerId)
  return { ...data, jobs: job.running ? [...others, job] : others }
})

/** The page's data (see getScratch). */
export const scratchViewQuery = (sessionId: string) => queryOptions({
  queryKey: ['video-scratch', sessionId],
  queryFn: () => getScratch({ data: { sessionId } }),
  meta: { reads: [resources.files('workspace', scratchFolder(sessionId)), resources.run('')], apply: applyRun },
})

/** H3's modes; refetched while a mode's files download. `start` names a mode whose missing files download now. */
export const scratchModesQuery = (start: string | null = null) => queryOptions({
  queryKey: start ? ['video-scratch-modes', start] : ['video-scratch-modes'],
  queryFn: () => getScratchModes({ data: { start } }),
  refetchInterval: (query) => query.state.data?.some((mode) => mode.files.frames === 'downloading' || mode.files.references === 'downloading') ? 2000 : false,
  meta: { reads: [resources.weightroomJobs, resources.weightroomModels] },
})

export const scratchVideoOptionsQuery = () => queryOptions({
  queryKey: ['video-scratch-video-options'], queryFn: () => getScratchVideoOptions(), meta: { reads: [resources.weightroomModels] },
})

export const scratchMusicOptionsQuery = () => queryOptions({
  queryKey: ['video-scratch-music-options'], queryFn: () => getScratchMusicOptions(), meta: { reads: [resources.weightroomModels] },
})

/** Where a chosen checkpoint stands (asking starts its INT8 copy once); a conversion's progress arrives with Weightroom's job events, never by polling. Off while no checkpoint is chosen. */
export const scratchCheckpointQuery = (name: string | null) => queryOptions({
  queryKey: ['video-scratch-checkpoint', name], queryFn: () => prepareScratchCheckpoint({ data: { name: name! } }), enabled: name !== null,
  meta: { reads: [resources.weightroomJobs, resources.weightroomModels] },
})

export const scratchLookOptionsQuery = (engine: string) => queryOptions({
  queryKey: ['video-scratch-look-options', engine], queryFn: () => getScratchLookOptions({ data: { engine } }), meta: { reads: [resources.weightroomModels, resources.library] },
})
