import { uuidv7 } from '~/lib/ids'
import { activeWorkspace } from '~/server/workspaces/session'
import type { AppPolicies } from '~/lib/policies/schema'
import { copyInto } from '~/server/pictures'
import { H3_FAST_EDGE, H3_FPS, H3_LIMITS, h3Canvas, H3_REFERENCE_FRAMES } from '~/lib/video/h3'
import { videoLimits } from '~/server/video/limits'
import type { ImageJob } from '~/lib/image-runs/types'
import type { GateModel } from '~/lib/models-gate/types'
import type { CheckpointState, MediaItem, ScratchMode, ScratchParts, ScratchRowMedia, ScratchSession, ScratchTake, ScratchView } from '../contracts/types'
import { queueVision } from '~/server/vision'
import { mediaData } from '../contracts/storage'
import { applyChange } from '../domain/changes'
import { clipKeys, takeKey, takeOfKey } from '../domain/clip'
import { newSession } from '../domain/defaults'
import { frameConflict, mediaUses, withoutMedia } from '../domain/place'
import { activeOutput, rowDraft, testRenderParts } from '../domain/rows'
import { LOOK_NAME, returnCuts, syncedPrompt } from '../domain/h3test-sync'
import { placeInRow, retimeRowGuide, rowMediaUses, rowsWithoutMedia, unplaceInRow } from '../domain/row-place'
import { layOutScript, type ScriptLayout } from '../domain/script'
import { adultRuleProblems } from '../domain/wardrobe'
import type { ScratchJobs, ScratchStore } from './context'
import { buildCheckpoints, loraFact, modeModelNames, musicChoices } from './options'
import type { ScratchService } from './service-types'

const VIDEO_ENGINE = 'minimax-h3'

/** Where the service gets what lives outside the plugin (tests replace these). */
export type ScratchServiceDeps = {
  store: ScratchStore
  jobs: ScratchJobs
  policies: () => Promise<AppPolicies>
  workspaceId: () => string
  /** The id of the video engine's first (default) mode. */
  defaultMode: () => Promise<string>
  /** Stops and forgets Bit's conversation of a session before it is deleted. */
  forgetAgent: (sessionId: string) => Promise<void>
  modes: (start: string | null) => Promise<ScratchMode[]>
  videoOptions: () => Promise<Awaited<ReturnType<ScratchService['videoOptions']>>>
  /** Starts (once) the INT8 copy of an H3 checkpoint a run would need and says where it stands. */
  prepareCheckpoint: (name: string) => Promise<CheckpointState>
  musicOptions: () => Promise<Awaited<ReturnType<ScratchService['musicOptions']>>>
  lookOptions: (engine: string) => Promise<Awaited<ReturnType<ScratchService['lookOptions']>>>
}

/** A take's hunted closed-mouth frame, when it was made (or is being made). */
const quietOf = (media: readonly MediaItem[], takeId: string): MediaItem | undefined =>
  media.find((item) => item.kind === 'picture' && item.origin.by === 'frame' && item.origin.take === takeId && item.origin.quiet === true && item.state !== 'failed')

/** How long a Look clip may take to be cut and placed before the call says so (the cut keeps going and lands in the bin). */
const CUT_WAIT_MS = 120_000
export function createScratchService(deps: ScratchServiceDeps): ScratchService {
  const { store, jobs } = deps

  // ---- H3Test: videos that keep themselves in line with their sources -----------------------------------------------------

  const syncing = new Map<string, Promise<void>>()
  /** The tests already brought in line since the app started. */
  const synced = new Set<string>()
  const syncAgain = new Set<string>()
  /** Brings a test's videos in line now (after a sync already running, which then runs once more), answered when done. */
  function syncNow(sessionId: string): Promise<void> {
    const running = syncing.get(sessionId)
    if (running) { syncAgain.add(sessionId); return running }
    const run = (async () => {
      try { do { syncAgain.delete(sessionId); await syncTest(sessionId) } while (syncAgain.has(sessionId)) } finally { syncing.delete(sessionId) }
    })()
    syncing.set(sessionId, run)
    return run
  }
  const syncSoon = (sessionId: string) => { void syncNow(sessionId).catch((error) => console.warn('H3Test: keeping the videos in line failed', error)) }

  /**
   * Every video of a test in line with its sources, in order (a follower reads the video above as this pass left it): a video that
   * follows (`linked`) starts on the last frame of the video above's active take, has its references and audio, and looks at
   * video 1's active take (one 5 s cut, shared); and every video's prompt names exactly the inputs its render sends, a follower's
   * look in video 1's words. Cuts are made once per take and reused; a cut that lands runs the sync again.
   */
  async function syncTest(sessionId: string): Promise<void> {
    const session = await store.session(sessionId)
    if (session?.kind !== 'test' || !session.rows.length) return
    const takes = await store.takes(sessionId)
    let media = await store.media(sessionId)
    const style = activeOutput(session.rows[0]!, takes)
    const context = { picture: null, variationsMax: (await deps.policies()).video.scratch.variationsMax, maxFrames: (await videoLimits()).maxFrames }
    let rows = session.rows
    for (let index = 0; index < rows.length; index++) {
      const row = rows[index]!
      const patch: { first?: string | null; media?: Partial<ScratchRowMedia> } = {}
      if (index > 0 && row.linked !== false) {
        const above = rows[index - 1]!
        // it starts where the video above ends, on its latest frame with her mouth closed (never mid-word)
        const take = activeOutput(above, takes)
        if (take) {
          let frame = quietOf(media, take.id)
          if (!frame) { frame = await jobs.quietFrame(sessionId, take.id); media = [...media, frame] }
          if (row.first !== frame.id) patch.first = frame.id
        }
        // its references and voice are the video above's; from video 3 on, video 1's look rides along as one closed-mouth still
        // (a picture: one frame for H3 to read where a video was 124, and no motion or speech to copy). A video whose references
        // the user placed or removed keeps them: only the start frame, audio and the look's words still follow.
        if (!row.ownPictures) {
          let pictures = above.media.pictures.filter((picture) => picture.name !== LOOK_NAME)
          if (style && index >= 2) {
            let look = quietOf(media, style.id)
            if (!look) { look = await jobs.quietFrame(sessionId, style.id); media = [...media, look] }
            pictures = [...pictures, { key: look.id, name: LOOK_NAME, notes: '', retention: 'attribute_transfer' }]
          }
          if (JSON.stringify(row.media.pictures) !== JSON.stringify(pictures)) (patch.media ??= {}).pictures = structuredClone(pictures)
        }
        if (JSON.stringify(row.media.audios) !== JSON.stringify(above.media.audios)) (patch.media ??= {}).audios = structuredClone(above.media.audios)
        // the old Look clips (videos cut from video 1's takes) come off: the still does their job
        const firstTakes = new Set(takes.filter((one) => one.rowId === rows[0]!.id).map((one) => one.id))
        const clips = row.media.videos.filter((video) => { const item = media.find((one) => one.id === video.key); return item?.origin.by === 'clip' && firstTakes.has(item.origin.take) })
        if (clips.length) (patch.media ??= {}).videos = row.media.videos.filter((video) => !clips.includes(video))
      }
      if (patch.first !== undefined || patch.media) {
        const updated = await store.update(sessionId, (current) => {
          const live = current.rows.find((one) => one.id === row.id)
          if (!live) return current
          // the user placed or removed a reference while this sync ran: its pictures are theirs from now on
          let next = patch
          if (live.ownPictures && patch.media?.pictures) {
            const { pictures: _pictures, ...media } = patch.media
            next = { ...patch, media: Object.keys(media).length ? media : undefined }
          }
          if (next.first === undefined && !next.media) return current
          return applyChange(current, { kind: 'row', rowId: row.id, row: next }, context)
        })
        rows = updated.rows
      }
      // a clean frame pinned where the video comes back from a detail's close-up: her reference picture, one frame after the cut,
      // so the shot after it starts as the picture shows her (H3's one time-local conditioning); the user's own guides stay
      {
        const current = rows[index]!
        const reference = current.media.pictures.find((picture) => picture.name !== LOOK_NAME)?.key
        const own = current.media.guides.filter((guide) => guide.key !== reference)
        const pinned = reference ? returnCuts(current.words.raw ?? '').filter((at) => at < current.seconds).map((at) => ({ key: reference, at: Math.round((at + 1 / H3_FPS) * 1000) / 1000 })) : []
        const guides = [...own, ...pinned].sort((a, b) => a.at - b.at).slice(0, H3_LIMITS.guides)
        if (JSON.stringify(guides) !== JSON.stringify(current.media.guides)) {
          const updated = await store.update(sessionId, (latest) => applyChange(latest, { kind: 'row', rowId: current.id, row: { media: { guides } } }, context))
          rows = updated.rows
        }
      }
      // its prompt names exactly what its render sends; a follower's look is video 1's, word for word
      const now = rows[index]!
      const raw = now.words.raw ?? ''
      const parts = testRenderParts(rowDraft({ ...session, rows }, now, []).parts, media, raw)
      const lead = index > 0 && now.linked !== false && rows[0]!.words.raw?.trim() ? { prompt: rows[0]!.words.raw!, pictures: rows[0]!.media.pictures.map((picture) => picture.key) } : null
      const synced = syncedPrompt(raw, parts, media, lead)
      if (synced !== raw) {
        const updated = await store.update(sessionId, (current) => applyChange(current, { kind: 'row', rowId: now.id, row: { words: { ...now.words, raw: synced } } }, context))
        rows = updated.rows
      }
    }
  }

  /**
   * A test video ready to render: in line with its sources, and every input it sends there and finished (a start frame or Look
   * clip still being cut is waited for, up to two minutes); what failed is said.
   */
  async function readyToRender(sessionId: string, rowId: string): Promise<void> {
    const until = Date.now() + 120_000
    for (;;) {
      await syncNow(sessionId)
      const session = await requireSession(sessionId)
      const row = session.rows.find((one) => one.id === rowId)
      if (!row) throw new Error('This video no longer exists.')
      const media = await store.media(sessionId)
      const keys = [row.first, row.media.last, row.media.audioAt?.key, row.media.control?.source.kind === 'video' ? row.media.control.source.key : null, ...row.media.guides.map((one) => one.key), ...row.media.pictures.map((one) => one.key), ...row.media.videos.map((one) => one.key), ...row.media.audios.map((one) => one.key)].filter((key): key is string => Boolean(key) && !takeOfKey(key!))
      const items = keys.map((key) => media.find((item) => item.id === key))
      const failed = items.find((item) => item?.state === 'failed')
      if (failed) throw new Error(`"${failed.label}" could not be made${failed.error ? `: ${failed.error}` : ''}. Take it off the video or recut it.`)
      const follows = session.rows[0]!.id !== row.id && row.linked !== false
      const index = session.rows.findIndex((one) => one.id === rowId)
      const style = follows && index >= 2 ? activeOutput(session.rows[0]!, await store.takes(sessionId)) : null
      const cutting = items.some((item) => !item || item.state === 'running') || (follows && media.some((item) => item.state === 'running' && (item.origin.by === 'clip' || item.origin.by === 'frame')))
      const lookMissing = Boolean(style) && !row.ownPictures && !row.media.pictures.some((picture) => { const origin = media.find((item) => item.id === picture.key)?.origin; return picture.name === LOOK_NAME && origin?.by === 'frame' && origin.take === style!.id })
      if (!cutting && !lookMissing) return
      if (Date.now() > until) throw new Error('A start frame or Look clip is taking too long to cut: try Render again in a moment.')
      await new Promise((resolve) => setTimeout(resolve, 500))
    }
  }

  async function requireSession(sessionId: string): Promise<ScratchSession> {
    const session = await store.session(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    return session
  }

  /** The picture the `auto` aspect follows: the draft's first frame. */
  async function firstPicture(session: ScratchSession) {
    const first = session.draft.parts.first
    const item = first ? await store.mediaItem(session.id, first) : null
    return item?.file?.width && item?.file.height ? { width: item.file.width, height: item.file.height } : null
  }

  /** A copy of the media a draft uses, into another session, with the draft's keys following them. */
  async function copyParts(from: string, to: string, parts: ScratchParts): Promise<ScratchParts> {
    const ids = new Map<string, string | null>()
    const copy = async (key: string): Promise<string | null> => {
      if (takeOfKey(key)) return null
      if (ids.has(key)) return ids.get(key)!
      const found = await store.readMediaFile(from, key)
      let next: string | null = null
      if (found?.item.file) {
        const item = await store.createMedia(to, { id: uuidv7(), kind: found.item.kind, label: found.item.label, origin: found.item.origin, state: 'running', ...found.item.picture ? { picture: found.item.picture } : {} })
        const { bytes: _bytes, ...facts } = found.item.file
        await store.saveMediaFile(to, item.id, found.bytes, facts)
        if (item.kind === 'picture' && facts.ext === 'png' && !found.item.picture?.vision) queueVision([{ store: store.source, path: mediaData(to, item.id, 'png'), bytes: found.bytes }])
        next = item.id
      }
      ids.set(key, next)
      return next
    }
    let next = parts
    for (const key of [...new Set([parts.first, parts.last, parts.audioAt?.key, ...parts.guides.map((i) => i.key), ...parts.pictures.map((i) => i.key), ...parts.videos.map((i) => i.key), ...parts.audios.map((i) => i.key)].filter((k): k is string => Boolean(k)))]) {
      const mapped = await copy(key)
      next = mapped === null ? withoutMedia(next, key) : renameKey(next, key, mapped)
    }
    return { ...next, continueFrom: null, control: next.control?.source.kind === 'rig' ? next.control : null }
  }
  const renameKey = (parts: ScratchParts, from: string, to: string): ScratchParts => ({
    ...parts,
    first: parts.first === from ? to : parts.first, last: parts.last === from ? to : parts.last,
    guides: parts.guides.map((i) => i.key === from ? { ...i, key: to } : i), pictures: parts.pictures.map((i) => i.key === from ? { ...i, key: to } : i),
    videos: parts.videos.map((i) => i.key === from ? { ...i, key: to } : i), audios: parts.audios.map((i) => i.key === from ? { ...i, key: to } : i),
    audioAt: parts.audioAt?.key === from ? { ...parts.audioAt, key: to } : parts.audioAt,
  })

  const service: ScratchService = {
    list: () => store.sessions(),

    async view(sessionId): Promise<ScratchView | null> {
      // work a restart left queued or running is marked failed first
      await jobs.settle(sessionId)
      const view = await store.view(sessionId)
      if (!view) return null
      // an H3Test is brought in line the first time it is read in this run of the app (its videos follow from then on, change by change)
      if (view.session.kind === 'test' && !synced.has(sessionId)) { synced.add(sessionId); syncSoon(sessionId) }
      const ids = new Set([...view.takes, ...view.media].map((item) => item.id))
      return { ...view, jobs: jobs.list(sessionId).filter((job) => ids.has(job.ownerId) && job.running) }
    },

    async create(input) {
      const source = input.from ? await requireSession(input.from) : null
      const now = Date.now()
      const id = uuidv7(now)
      const kind = input.kind ?? source?.kind ?? 'string'
      // a new test is numbered after the ones there are (H3Test, H3Test 2…), so the tree tells them apart until the user names them
      const tests = kind === 'test' && !source && !input.name?.trim() ? new Set((await store.sessions()).filter((one) => one.kind === 'test').map((one) => one.name)) : null
      const testName = tests ? ['H3Test', ...Array.from({ length: tests.size + 1 }, (_, at) => `H3Test ${at + 2}`)].find((name) => !tests.has(name))! : 'H3Test'
      const fresh = newSession({ id, name: input.name?.trim() || (source ? `${source.name} copy` : kind === 'test' ? testName : 'Scratch'), mode: source?.video.mode ?? await deps.defaultMode(), now, kind })
      if (!source) return await store.create(fresh)
      const created = await store.create({
        ...fresh, video: structuredClone(source.video), pictures: structuredClone(source.pictures), edits: structuredClone(source.edits), music: structuredClone(source.music),
        overrides: structuredClone(source.overrides), rules: structuredClone(source.rules), draft: { parts: fresh.draft.parts, words: structuredClone(source.draft.words) }, ...source.opening ? { opening: source.opening } : {},
      })
      try {
        const parts = await copyParts(source.id, id, source.draft.parts)
        // the string's rows: the words and settings, without the takes (they stay with the source); the start pictures of row 1 and the new scenes are copied like the draft's
        const rows = await Promise.all(source.rows.map(async (row, index) => ({
          ...structuredClone(row), id: crypto.randomUUID(), chosenTakeId: null,
          first: !(index === 0 || row.fresh === true) || !row.first ? null : row.first === source.draft.parts.first ? parts.first : (await copyParts(source.id, id, { ...fresh.draft.parts, first: row.first })).first,
        })))
        return await store.update(id, (session) => ({ ...session, draft: { ...session.draft, parts }, rows }))
      } catch (error) {
        await store.remove(created.id).catch(() => {})
        throw error
      }
    },

    async remove(sessionId) {
      // Bit first (he can start work), then the work, so nothing writes into the session once it is gone
      await deps.forgetAgent(sessionId)
      await jobs.cancelSession(sessionId)
      await store.remove(sessionId)
    },

    async change(sessionId, change, expectedRevision) {
      const current = await requireSession(sessionId)
      const context = { picture: change.kind === 'video' && change.video.aspect === 'auto' ? await firstPicture(current) : null, variationsMax: (await deps.policies()).video.scratch.variationsMax, maxFrames: (await videoLimits()).maxFrames }
      const changed = await store.update(sessionId, (session) => applyChange(session, change, context), expectedRevision)
      // an H3Test video deleted takes its renders with it (stopped first); in a Scratch string a removed row's takes stay
      if (change.kind === 'removeRow' && current.kind === 'test') {
        for (const take of (await store.takes(sessionId)).filter((one) => one.rowId === change.rowId)) {
          await jobs.cancel(sessionId, take.id)
          await store.removeTake(sessionId, take.id)
        }
      }
      if (current.kind === 'test') syncSoon(sessionId)
      return changed
    },

    async applyScript(sessionId) {
      const before = await requireSession(sessionId)
      // the adult rule is checked again as the script goes onto the rows: the workspace's setting or the cast may have changed since
      if (before.script) {
        const adult = await (await import('~/server/models-policy/policy')).modelPolicy().then((policy) => policy.nsfwAllowed === true).catch(() => false)
        const barred = adultRuleProblems(before.script, adult)
        if (barred.length) throw new Error(`The script cannot be laid out: ${barred.slice(0, 3).join(' ')}`)
      }
      const takes = await store.takes(sessionId)
      // each row's length lands on the grid within what the video engine's card runs well
      const context = { maxFrames: (await videoLimits()).maxFrames }
      let layout: ScriptLayout | null = null
      const session = await store.update(sessionId, (current) => {
        const done = layOutScript(current, takes, Date.now(), context)
        layout = done.layout
        return done.session
      })
      return { session, layout: layout! }
    },

    async importFiles(sessionId, files) {
      await requireSession(sessionId)
      const items: MediaItem[] = []
      for (const file of files) items.push(await jobs.importFile(sessionId, file))
      return items
    },

    async importPictures(sessionId, pictures) {
      await requireSession(sessionId)
      const added: MediaItem[] = []
      for (const ref of pictures) {
        const copy = await copyInto(store.source, ref)
        if (!copy) throw new Error('That picture is gone or not finished.')
        added.push(await jobs.addPicture(sessionId, { label: (copy.stored.lineage.at(-1)?.label ?? 'picture').slice(0, 80), origin: { by: 'picture', source: ref.source, ref: ref.ref }, png: copy.png, picture: copy.stored }))
      }
      return added
    },

    async makePicture(sessionId, input) {
      await requireSession(sessionId)
      return await jobs.makePicture(sessionId, input)
    },
    pictureSetup: (sessionId) => jobs.pictureSetup(sessionId),
    async makeMusic(sessionId, input) {
      await requireSession(sessionId)
      const caption = input.caption.trim()
      if (!caption) throw new Error('A song needs a caption: its genre, tempo and mood, the vocals and the arrangement.')
      const { seconds } = await deps.musicOptions()
      if (!Number.isFinite(input.seconds) || input.seconds < seconds.min || input.seconds > seconds.max) throw new Error(`A song runs ${seconds.min} to ${seconds.max} seconds: ${input.seconds} s is outside that.`)
      return await jobs.makeMusic(sessionId, { ...input, caption, lyrics: input.lyrics.trim() })
    },
    async editPicture(sessionId, input) {
      await requireSession(sessionId)
      return await jobs.editPicture(sessionId, input)
    },
    extractFrame: (sessionId, input) => jobs.extractFrame(sessionId, input),
    cutClip: (sessionId, input, then) => jobs.cutClip(sessionId, input, then),
    async continueVideo(sessionId, fromRowId, words) {
      const session = await requireSession(sessionId)
      const takes = await store.takes(sessionId)
      const media = await store.media(sessionId)
      const source = session.rows.find((row) => row.id === fromRowId)
      if (!source) throw new Error('There is no such video.')
      const take = activeOutput(source, takes)
      const style = activeOutput(session.rows[0]!, takes)
      // a new video at the end that follows: its start, references and look come from the sync, and change when their sources do;
      // its own inputs (guides, cue, control, other reference videos) are the source's, its cut clips are not
      const added = await service.change(sessionId, { kind: 'addRow', after: session.rows.at(-1)!.id, words: { ...structuredClone(source.words), ...words } })
      const row = added.rows.at(-1)!
      const videos = source.media.videos.filter((video) => media.find((item) => item.id === video.key)?.origin.by !== 'clip')
      await service.change(sessionId, { kind: 'row', rowId: row.id, row: { linked: true, first: source.first, media: { ...structuredClone(source.media), last: null, videos } } })
      await service.change(sessionId, { kind: 'active', rowId: row.id })
      // it stands complete when this returns: its start frame and Look clip cut and placed, its prompt in line with them
      await readyToRender(sessionId, row.id).catch(() => {})
      return { rowId: row.id, frameFrom: take?.id ?? null, lookFrom: style && row.id !== session.rows[0]!.id ? style.id : null }
    },

    async recutStart(sessionId, rowId) {
      const session = await requireSession(sessionId)
      const index = session.rows.findIndex((row) => row.id === rowId)
      if (index < 0) throw new Error('There is no such video.')
      if (index === 0) throw new Error('The first video has no video before it to start from.')
      const above = session.rows[index - 1]!
      if (!activeOutput(above, await store.takes(sessionId))) throw new Error(`Video ${index} has no finished take to start from yet.`)
      // from now on the video follows: the sync cuts its start from the video above, takes its references and audio, and its look
      // from video 1, and does again whenever those change
      const before = session.rows[index]!.media.audios.length
      await service.change(sessionId, { kind: 'row', rowId, row: { linked: true } })
      await readyToRender(sessionId, rowId)
      const after = (await requireSession(sessionId)).rows.find((row) => row.id === rowId)?.media.audios.length ?? before
      return { audios: Math.max(0, after - before), look: true }
    },

    async recutLook(sessionId, rowId) {
      const session = await requireSession(sessionId)
      const index = session.rows.findIndex((row) => row.id === rowId)
      if (index < 0) throw new Error('There is no such video.')
      if (index === 0) throw new Error('Video 1 is the look every other video follows.')
      if (!activeOutput(session.rows[0]!, await store.takes(sessionId))) throw new Error('Video 1 has no finished take to take the look from yet.')
      // the look is the sync's: the video follows from now on and takes video 1's closed-mouth still (and its start frame) by itself
      await service.change(sessionId, { kind: 'row', rowId, row: { linked: true } })
      await readyToRender(sessionId, rowId)
    },

    async takeAsReference(sessionId, rowId, takeId) {
      const take = await store.take(sessionId, takeId)
      if (take?.state !== 'ready') throw new Error('Only a finished video can be a reference.')
      const length = take.seconds ?? take.frames / H3_FPS
      if (length < 2) throw new Error('A reference video runs at least 2 seconds.')
      // the end of the take, where the next video picks up: its last 124 frames (about 5 s), as a continuation's reference; a whole
      // take is thousands of tokens more for H3 to read and makes every render several times slower (151 s became 567 s)
      const from = Math.max(0, length - H3_REFERENCE_FRAMES / H3_FPS)
      // answered once the clip is cut and on the video (or why not): a prompt written next can name it, and a failure is said
      let settle!: (error: unknown) => void
      const placed = new Promise<void>((resolve, reject) => { settle = (error) => error ? reject(error) : resolve() })
      const item = await jobs.cutClip(sessionId, { take: takeId, from, to: length }, async (ready, failed) => {
        if (!ready) { settle(new Error(failed ?? 'Cutting the Look clip failed.')); return }
        // the look only: the clip's sound (the other video's speech) never goes in with it
        try { await service.placeInRow(sessionId, rowId, { media: ready.id, role: 'video', options: { use: 'reference', audio: false } }); settle(null) } catch (error) { settle(error); throw error }
      })
      const timeout = setTimeout(() => settle(new Error('Cutting the Look clip took too long: it is in the bin, and Recut look places it.')), CUT_WAIT_MS)
      try { await placed } finally { clearTimeout(timeout) }
      return item
    },
    readMedia: (sessionId, mediaId) => store.readMediaFile(sessionId, mediaId),

    async renameMedia(sessionId, mediaId, label) {
      const name = label.trim()
      if (!name) throw new Error('A media item needs a name.')
      return await store.patchMedia(sessionId, mediaId, { label: name })
    },

    async deleteMedia(sessionId, mediaId, force = false) {
      const session = await requireSession(sessionId)
      const item = await store.mediaItem(sessionId, mediaId)
      if (!item) return
      const uses = mediaUses(session.draft.parts, mediaId)
      if (uses.length && !force) throw new Error(`"${item.label}" is used by the draft (${uses.map((use) => use.role.replace('_', ' ')).join(', ')}): take it out first.`)
      const inRows = rowMediaUses(session, mediaId)
      if (inRows.length && !force) throw new Error(`"${item.label}" is used by ${inRows.map((use) => `row ${use.row} (${use.role.replace('_', ' ')})`).join(', ')}: take it out first.`)
      await jobs.cancel(sessionId, mediaId)
      await store.update(sessionId, (current) => {
        const rows = rowsWithoutMedia(current.rows, mediaId)
        return uses.length || inRows.length ? { ...current, rows, draft: { ...current.draft, parts: withoutMedia(current.draft.parts, mediaId) } } : current
      })
      await store.removeMedia(sessionId, mediaId)
    },

    async placeInRow(sessionId, rowId, input) {
      if (takeOfKey(input.media)) throw new Error('A take goes into a row as a piece of it: cut a clip of it into the bin first (2 to 15 s for a reference video).')
      const media = await store.mediaItem(sessionId, input.media)
      if (!media) throw new Error('There is no such item in the bin.')
      const placed = await store.update(sessionId, (current) => {
        const placed = placeInRow(current, rowId, media, input.role, input.options)
        if ('problem' in placed) throw new Error(placed.problem)
        // an H3Test video's references are its own once the user places one: the sync would replace them from the video above
        const row = current.kind === 'test' && input.role === 'picture' ? { ...placed.row, ownPictures: true } : placed.row
        return { ...current, rows: current.rows.map((item) => item.id === rowId ? row : item) }
      })
      if (placed.kind === 'test') syncSoon(sessionId)
      return placed
    },
    async unplaceInRow(sessionId, rowId, input) {
      const changed = await store.update(sessionId, (current) => {
        const row = unplaceInRow(current, rowId, input.role, input.index)
        // taking a reference off is the user's too: a follower must not put it back from the video above
        const kept = current.kind === 'test' && input.role === 'picture' ? { ...row, ownPictures: true } : row
        return { ...current, rows: current.rows.map((item) => item.id === rowId ? kept : item) }
      })
      if (changed.kind === 'test') syncSoon(sessionId)
      return changed
    },
    async retimeRowGuide(sessionId, rowId, input) {
      const changed = await store.update(sessionId, (current) => {
        const row = retimeRowGuide(current, rowId, input.index, input.at)
        return { ...current, rows: current.rows.map((item) => item.id === rowId ? row : item) }
      })
      if (changed.kind === 'test') syncSoon(sessionId)
      return changed
    },

    render: (sessionId, input) => jobs.render(sessionId, input),
    async renderRow(sessionId, rowId, input) {
      // H3Test: the video is brought in line with its sources and its inputs are all there before it renders, never out of step
      const test = (await requireSession(sessionId)).kind === 'test'
      if (test) await readyToRender(sessionId, rowId)
      const takes = await jobs.renderRow(sessionId, rowId, input)
      // a finished take can change what follows it (the newest is a video's active take): the followers catch up
      if (test) void jobs.wait(sessionId, takes.map((take) => take.id), 86_400_000).then(() => syncSoon(sessionId))
      return takes
    },
    async chooseTake(sessionId, rowId, takeId) {
      const take = await store.take(sessionId, takeId)
      if (!take || take.rowId !== rowId) throw new Error('That take was not made for this row.')
      if (take.state !== 'ready') throw new Error(`Take ${take.number} is ${take.state}: only a finished take can be chosen.`)
      const chosen = await store.update(sessionId, (session) => {
        if (!session.rows.some((row) => row.id === rowId)) throw new Error('There is no such row.')
        return { ...session, rows: session.rows.map((row) => row.id === rowId ? { ...row, chosenTakeId: takeId } : row) }
      })
      // another active take: the videos that follow this one catch up
      if (chosen.kind === 'test') syncSoon(sessionId)
      return chosen
    },
    stitch: async (sessionId) => {
      await requireSession(sessionId)
      return await jobs.stitch(sessionId)
    },
    cleanSound: async (sessionId, takeId) => {
      await requireSession(sessionId)
      return await jobs.cleanSound(sessionId, takeId)
    },
    async cancelTake(sessionId, takeId) { await jobs.cancel(sessionId, takeId) },
    async keepTake(sessionId, takeId, kept) { return await store.patchTake(sessionId, takeId, { kept }) },

    async deleteTake(sessionId, takeId) {
      await jobs.cancel(sessionId, takeId)
      await store.removeTake(sessionId, takeId)
      // a draft that continued this take loses its start
      await store.update(sessionId, (session) => {
        const draft = session.draft.parts.continueFrom?.key === takeKey(takeId) ? { ...session.draft, parts: { ...session.draft.parts, continueFrom: null } } : session.draft
        // a row that used it has no chosen take until it is rendered again or another is chosen
        const rows = session.rows.some((row) => row.chosenTakeId === takeId) ? session.rows.map((row) => row.chosenTakeId === takeId ? { ...row, chosenTakeId: null } : row) : session.rows
        return draft === session.draft && rows === session.rows ? session : { ...session, draft, rows }
      })
      // the deleted take may have been a video's active one: the videos that follow it catch up
      syncSoon(sessionId)
    },

    async reuseTake(sessionId, takeId) {
      const take = await store.take(sessionId, takeId)
      if (!take) throw new Error('That take no longer exists.')
      const present = new Set((await store.media(sessionId)).map((item) => item.id))
      const takes = new Set((await store.takes(sessionId)).map((item) => item.id))
      const { task: _task, seconds, width, height, ...parts } = take.clip
      let kept: ScratchParts = structuredClone(parts)
      // what the take used and the bin no longer has is left out
      const lost = (key: string) => takeOfKey(key) ? !takes.has(takeOfKey(key)!) : !present.has(key)
      for (const key of clipKeys(take.clip)) if (lost(key)) kept = withoutMedia(kept, key)
      const tuning = take.tuning
      return await store.update(sessionId, (session) => ({
        ...session,
        video: {
          ...session.video, mode: tuning.mode, steps: tuning.steps, sampler: tuning.sampler, scheduler: tuning.scheduler, shift: tuning.shift, attention: tuning.attention,
          sparse: tuning.sparse, refDetail: tuning.refDetail, loras: tuning.loras.map((lora) => ({ ...lora })), ...tuning.sound ? { sound: { ...tuning.sound } } : {}, seconds, size: { width, height },
          // the take's checkpoint goes back for its own task; the other task keeps the session's
          checkpoints: { ...session.video.checkpoints, [take.clip.task]: tuning.checkpoint ?? null },
          aspect: (['16:9', '9:16', '1:1', '4:3', '3:4', '21:9', '2:3', '3:2'] as const).find((aspect) => [null, H3_FAST_EDGE].some((edge) => { const size = h3Canvas(aspect, null, edge); return size.width === width && size.height === height })) ?? 'custom',
        },
        draft: { parts: kept, words: structuredClone(take.words) },
      }))
    },

    async continueFrom(sessionId, takeId, audio) {
      const take = await store.take(sessionId, takeId)
      if (take?.state !== 'ready') throw new Error('Only a finished take can be continued.')
      return await store.update(sessionId, (session) => {
        const parts: ScratchParts = { ...session.draft.parts, first: null, continueFrom: { key: takeKey(takeId), audio } }
        const conflict = frameConflict(parts)
        if (conflict) throw new Error(`A clip cannot continue a take beside reference pictures, videos or audio: take the references out first.`)
        return { ...session, draft: { ...session.draft, parts } }
      })
    },

    takeSheets: (sessionId, takeId) => jobs.sheets(sessionId, takeId),
    async setJudgement(sessionId, takeId, judgement) { return await store.patchTake(sessionId, takeId, { judgement }) },

    jobs: (sessionId): ImageJob[] => [...jobs.list(sessionId)],
    wait: (sessionId, ownerIds, ms, signal) => jobs.wait(sessionId, ownerIds, ms, signal),
    async cancelAll(sessionId) {
      if (sessionId) await jobs.cancelSession(sessionId)
      else await jobs.cancelAll('Stopped.', deps.workspaceId())
    },

    modes: (start) => deps.modes(start ?? null),
    videoOptions: () => deps.videoOptions(),
    prepareCheckpoint: (name) => deps.prepareCheckpoint(name),
    musicOptions: () => deps.musicOptions(),
    lookOptions: (engine) => deps.lookOptions(engine),
  }
  return service
}

/** The service on the real stores, jobs and engine catalog. */
export function defaultScratchServiceDeps(store: ScratchStore, jobs: ScratchJobs): ScratchServiceDeps {
  return {
    store, jobs,
    policies: async () => (await import('~/server/policies/store')).readPolicies(),
    workspaceId: () => {
      const active = activeWorkspace()
      if (!active) throw new Error('No workspace is open.')
      return active.storeId
    },
    defaultMode: async () => {
      const [{ engineRegistry }, { readCatalog }] = await Promise.all([import('~/lib/engines'), import('~/server/catalog/store')])
      const mode = engineRegistry(await readCatalog()).videoDeclaration(VIDEO_ENGINE).modes?.[0]
      if (!mode) throw new Error('The video engine declares no modes.')
      return mode.id
    },
    forgetAgent: async (sessionId) => { await (await import('~/server/agents/sessions')).agentSessions.forget('video-scratch', sessionId) },
    modes: async (start) => {
      const [{ engineRegistry }, { readCatalog }, { modelsGate }] = await Promise.all([import('~/lib/engines'), import('~/server/catalog/store'), import('~/server/models-gate/gate')])
      const engine = engineRegistry(await readCatalog()).videoDeclaration(VIDEO_ENGINE)
      const state = (files: GateModel[]): 'ready' | 'missing' | 'downloading' =>
        files.length && files.every((file) => file.state === 'present') ? 'ready' : files.some((file) => ['downloading', 'waiting', 'paused'].includes(file.state)) ? 'downloading' : 'missing'
      return await Promise.all((engine.modes ?? []).map(async (mode): Promise<ScratchMode> => {
        const stagesOf = (setup: typeof mode.frames) => [setup.stage, setup.lora?.stage].filter((stage): stage is string => Boolean(stage))
        const filesOf = async (setup: typeof mode.frames) => (await Promise.all(stagesOf(setup).map((stage) => modelsGate().stage(stage, start === mode.id)))).flat()
        const [frames, references] = await Promise.all([filesOf(mode.frames), filesOf(mode.references)])
        const loading = [...frames, ...references].filter((file) => file.progress && file.progress.bytesTotal)
        return {
          id: mode.id, label: mode.label, description: mode.description,
          steps: { frames: mode.frames.steps.final, references: mode.references.steps.final },
          lora: { frames: Boolean(mode.frames.lora), references: Boolean(mode.references.lora) },
          files: { frames: state(frames), references: state(references) },
          progress: loading.length ? loading.reduce((sum, file) => sum + file.progress!.bytesDone / file.progress!.bytesTotal!, 0) / loading.length : null,
        }
      }))
    },
    videoOptions: async () => {
      const [{ engineModelCatalog }, { engineRegistry }, { readCatalog }] = await Promise.all([import('~/server/image-inference/catalog'), import('~/lib/engines'), import('~/server/catalog/store')])
      const catalog = await engineModelCatalog(VIDEO_ENGINE)
      const engine = engineRegistry(await readCatalog()).videoDeclaration(VIDEO_ENGINE)
      const names = engine.embeddings?.names ?? []
      return {
        loras: catalog.loras.map((lora) => ({ name: lora.name, title: lora.title, trigger: lora.triggerWords, strength: loraFact(lora).strength ?? null })),
        embeddings: names.map((name) => name.startsWith('minimaxh3_') ? name : `minimaxh3_${name}`),
        checkpoints: buildCheckpoints(catalog.models, modeModelNames(engine)),
      }
    },
    prepareCheckpoint: async (name) => {
      const { modelCopyState } = await import('~/server/image-runs/support')
      return await modelCopyState(VIDEO_ENGINE, name, true)
    },
    musicOptions: () => musicChoices(),
    lookOptions: async (engine) => {
      const { engineModelCatalog } = await import('~/server/image-inference/catalog')
      const catalog = await engineModelCatalog(engine)
      return {
        models: catalog.models.map((model) => ({ name: model.name, title: model.title })),
        loras: catalog.loras.map((lora) => ({ name: lora.name, title: lora.title, trigger: lora.triggerWords, strength: lora.strength ?? null })),
        defaultModel: catalog.defaultModel,
      }
    },
  }
}
