import { mkdir, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath as fromFileUrl } from 'node:url'
import { parseReference } from '../../core/mod.ts'
import type { LearnDeps, LibraryApi, MediaFetcher, Sources } from '../../core/src/ports.ts'
import type { JobType, RegisterInput, ViewLink } from '../../core/src/types.ts'
import { createHttp, createMediaFetcher } from '../../http/mod.ts'
import { createLimitsResolver, learnModel, loadAssistantLimits } from '../../assistant/mod.ts'
import { openLibrary, removeStorage } from '../../library/mod.ts'
import { civitaiApiUrl, createCivitaiSource } from '../../source-civitai/mod.ts'
import { createHuggingFaceSource } from '../../source-huggingface/mod.ts'
import { createModelScopeSource } from '../../source-modelscope/mod.ts'
import { openAi } from './ai.ts'
import { createApp, VERSION } from './app.ts'
import { ensureToken } from './auth.ts'
import { resolveUrl, urlBytes } from './url-source.ts'
import { createEventHub } from './events.ts'
import { createJobRunner, createJobStore, type JobHandler } from './jobs.ts'
import { resolveFileSelection } from './selection.ts'
import { openSourceCache, type SourceCacheOptions } from './source-cache.ts'
import { openResearch } from './research.ts'
import { createThumbCache } from './thumbs.ts'
import { createStorage } from './storage.ts'
import { openUsage } from './usage.ts'

/**
 * Builds the whole service for one weightroom home: library, sources (keys from
 * the environment), media fetcher, persisted jobs, events and the HTTP app.
 * `main.ts` serves it; the CLI's `serve` uses the same function.
 */
export type ServerOptions = {
  home: string
  env?: Record<string, string | undefined>
  /** replace the real Civitai / Hugging Face sources and media fetcher (tests) */
  sources?: Sources
  media?: MediaFetcher
  /**
   * replace parts of the model assistant (tests): its `learnModel`, `fetch`, `backoffMs` and fixed `limits` (no discovery);
   * the provider, model and credential always come from the AI settings, so the assistant is on only when they say so
   */
  assistant?: Partial<Pick<LearnDeps, 'learnModel' | 'fetch' | 'backoffMs' | 'limits'>>
  /** the `fetch` used for AI providers (model lists, tests, account sign-in; tests); absent: the real one */
  aiFetch?: typeof fetch
  /** the source cache's freshness, retention and clock (tests); absent: WEIGHTROOM_SOURCE_CACHE_HOURS / _RETAIN_DAYS and the real clock */
  sourceCache?: Partial<Pick<SourceCacheOptions, 'ttlMs' | 'retainMs' | 'now'>>
}

/** Hours (or days) from the environment: a number of at least `min`, else the default; anything else stops the start. */
function durationFrom(env: Record<string, string | undefined>, name: string, fallback: number, unitMs: number, min: number): number {
  const raw = env[name]?.trim()
  if (!raw) return fallback * unitMs
  const value = Number(raw)
  if (!Number.isFinite(value) || value < min) throw new Error(`${name} must be a number of at least ${min}, not "${raw}".`)
  return value * unitMs
}

/**
 * Hosts model images are fetched from: Civitai's, Hugging Face's (repo files, card uploads and their
 * CDNs), and GitHub's raw content hosts, where many HF model cards keep their sample images.
 */
export const MEDIA_HOSTS = [
  'image.civitai.com', 'imagecache.civitai.com', 'civitai.com', 'civitai.red',
  'huggingface.co', '*.huggingface.co', '*.hf.co',
  'modelscope.cn', '*.modelscope.cn', 'img.alicdn.com',
  'raw.githubusercontent.com', 'user-images.githubusercontent.com',
]

/**
 * A source API's gate from the environment (`<PREFIX>_CONCURRENCY`: requests in flight at once, at least 1;
 * `<PREFIX>_INTERVAL_MS`: the least time between two starts, at least 0); unset values keep the source's own defaults.
 */
function gateFrom(env: Record<string, string | undefined>, prefix: string): { maxConcurrent?: number; minIntervalMs?: number } {
  const read = (name: string, min: number) => {
    const raw = env[name]?.trim()
    if (!raw) return undefined
    const value = Number(raw)
    if (!Number.isInteger(value) || value < min) throw new Error(`${name} must be a whole number of at least ${min}, not "${raw}".`)
    return value
  }
  const maxConcurrent = read(`${prefix}_CONCURRENCY`, 1)
  const minIntervalMs = read(`${prefix}_INTERVAL_MS`, 0)
  return { ...(maxConcurrent !== undefined ? { maxConcurrent } : {}), ...(minIntervalMs !== undefined ? { minIntervalMs } : {}) }
}

/** The real sources with keys from the environment (also used by the CLI). `keys` says which are set, never what they are. */
export function createSources(env: Record<string, string | undefined>): { sources: Sources; keys: { hf: boolean; civitai: boolean; modelscope: boolean } } {
  const hfToken = env.HF_TOKEN || env.HUGGING_FACE_HUB_TOKEN || undefined
  const civitaiKey = env.CIVITAI_API_KEY || env.CIVITAI_TOKEN || undefined
  const msToken = env.MODELSCOPE_API_TOKEN || env.MODELSCOPE_TOKEN || undefined
  return {
    sources: {
      civitai: createCivitaiSource({ apiKey: civitaiKey, baseUrl: civitaiApiUrl(env.WEIGHTROOM_CIVITAI_API), gate: gateFrom(env, 'WEIGHTROOM_CIVITAI') }),
      hf: createHuggingFaceSource({ token: hfToken, gate: gateFrom(env, 'WEIGHTROOM_HF') }),
      modelscope: createModelScopeSource({ token: msToken, gate: gateFrom(env, 'WEIGHTROOM_MODELSCOPE') }),
    },
    keys: { hf: Boolean(hfToken), civitai: Boolean(civitaiKey), modelscope: Boolean(msToken) },
  }
}

const list = (value: string | undefined) => (value ?? '').split(/[\s,]+/).map((item) => item.trim().toLowerCase()).filter(Boolean)

export async function createServer(options: ServerOptions) {
  const env = options.env ?? ({ ...process.env } as Record<string, string>)
  const home = options.home
  // typed against the interface (not the concrete class) so job params can carry the fields
  // ports.ts already declares (link, asFolder, …) without excess-property friction at call sites
  const library: LibraryApi = await openLibrary(home, { create: true })
  // where forged LoRAs wait to be registered (`POST /api/models/local`); the forge's ComfyUI writes into inbox/forge/
  await mkdir(join(home, 'inbox', 'forge'), { recursive: true })
  // and where merged models wait (Model Studio's merge engine writes into inbox/merge/)
  await mkdir(join(home, 'inbox', 'merge'), { recursive: true })
  const stateDir = join(home, 'state')
  const token = await ensureToken(stateDir)

  const real = createSources(env)
  const http = createHttp({ userAgent: `weightroom/${VERSION}` })
  // searches, model pages and vocabularies are answered from <home>/cache/sources.sqlite while fresh (source-cache.ts)
  const sourceCache = openSourceCache({
    path: join(home, 'cache', 'sources.sqlite'),
    ttlMs: options.sourceCache?.ttlMs ?? durationFrom(env, 'WEIGHTROOM_SOURCE_CACHE_HOURS', 12, 3_600_000, 0),
    retainMs: options.sourceCache?.retainMs ?? durationFrom(env, 'WEIGHTROOM_SOURCE_CACHE_RETAIN_DAYS', 30, 86_400_000, 1),
    keyed: { civitai: real.keys.civitai, hf: real.keys.hf, modelscope: real.keys.modelscope },
    ...(options.sourceCache?.now ? { now: options.sourceCache.now } : {}),
  })
  const sources: Sources = sourceCache.wrap(options.sources ?? real.sources)
  // what was concluded about remote models: state, kept when the cache is deleted (research.ts)
  const research = openResearch(join(stateDir, 'research.sqlite'))
  const media = options.media ?? createMediaFetcher(http, { allowHosts: MEDIA_HOSTS, maxBytes: 25 * 1024 * 1024 })
  const thumbs = createThumbCache(join(home, 'cache', 'thumbs'), media)
  const hub = createEventHub()
  // The WEIGHTROOM_AI_* variables AIStudio used to send are ignored: the model assistant is Weightroom's own setting
  // (Settings › AI providers, state/ai.json and the private state/ai-secrets.json), applied live without a restart.
  const ignored = Object.keys(env).filter((key) => key.startsWith('WEIGHTROOM_AI_') && env[key])
  if (ignored.length > 0) console.error(`[weightroom] ${ignored.join(', ')} ${ignored.length === 1 ? 'is' : 'are'} ignored: the model assistant is configured in Settings › AI providers.`)
  // turning the assistant on queues the backfill; turning it off (or away from a usable provider) cancels the learn jobs still open, so nothing calls a provider
  let wasReady = false
  const ai = await openAi(stateDir, {
    fetch: options.aiFetch,
    log: (message) => console.error(message),
    changed: () => {
      hub.publish({ type: 'ai.changed' })
      const ready = ai.assistantReady()
      if (ready === wasReady) return
      wasReady = ready
      if (ready) backfillLearning()
      else for (const type of ['learn', 'learn-all'] as const) for (const job of jobs.list({ state: ['queued', 'running', 'paused'], type })) runner.cancel(job.id)
    },
  })
  wasReady = ai.assistantReady()
  // the model's context window and answer limit are read from its server (`GET <base>/models`) before the first learning call:
  // an explicit bound in the settings beats what it reports, which beats the default; a failed read never fails learning.
  // One resolver per provider endpoint, model and bounds, so changing any of them asks again.
  const resolvers = new Map<string, ReturnType<typeof createLimitsResolver>>()
  /** The assistant as the library drives it, for this call: the provider, model and credential now in the settings (a sign-in token refreshed); null while it is off or unusable. */
  async function currentAssistant(): Promise<LearnDeps | null> {
    const current = await ai.assistantConfig()
    if (!current) return null
    const { config, bounds } = current
    const key = JSON.stringify([config.baseUrl, config.model, bounds])
    let resolver = resolvers.get(key)
    if (!resolver) {
      resolver = createLimitsResolver({ config, bounds, fetch: options.assistant?.fetch, log: (message) => console.error(message) })
      resolvers.clear()
      resolvers.set(key, resolver)
    }
    const found = resolver
    const learn = options.assistant?.learnModel ?? learnModel
    return {
      ...options.assistant,
      config,
      limits: options.assistant?.limits ?? loadAssistantLimits(bounds),
      learnModel: async (input) => await learn({ ...input, limits: options.assistant?.limits ?? await found.resolve(input.signal) }),
    }
  }
  // learn jobs share these slots, so the model server sees at most `concurrency` requests at once; the size follows the settings
  let slotSize = 1
  let learnSlots = createSlots(slotSize)
  function slotsFor(size: number) {
    if (size !== slotSize) {
      slotSize = size
      learnSlots = createSlots(size)
    }
    return learnSlots
  }
  const concurrencyNow = (): number => ai.settings().assistant.bounds.concurrency ?? 1
  const jobs = createJobStore(join(stateDir, 'jobs.sqlite'))
  const usage = openUsage(join(stateDir, 'usage.sqlite'))
  const storage = createStorage({ library, jobs, usage })

  /** Queues a learn job after an install or resync; learning never blocks them, and while the assistant is off nothing is queued. */
  function queueLearn(ids: string[]) {
    if (ai.assistantReady() && ids.length > 0) runner.submit('learn', `Learn ${ids.length} model(s)`, { ids })
  }

  /**
   * Learns the records, up to `concurrency` at once (shared with every other learn job); the assistant's own failures are kept
   * on the record (`learning`), not on the job. Records this job already finished (it was paused or the service restarted) are
   * skipped. A pause or shutdown stops it with the unfinished records back at `pending`.
   */
  async function learnRecords(ids: string[], force: boolean, ctx: Parameters<JobHandler>[1], done: readonly string[]) {
    if (!ai.assistantReady()) throw new Error('The model assistant is off or not set up (Settings › AI providers).')
    const skip = new Set(force ? done : [])
    const todo = ids.filter((id) => !skip.has(id))
    let finished = ids.length - todo.length
    const failed: string[] = []
    ctx.progress({ filesTotal: ids.length, filesDone: finished })
    let next = 0
    const worker = async () => {
      while (next < todo.length) {
        ctx.signal.throwIfAborted()
        const id = todo[next++]
        const record = await library.get(id)
        if (!record) {
          ctx.progress({ filesDone: ++finished })
          continue
        }
        await slotsFor(concurrencyNow()).run(async () => {
          ctx.signal.throwIfAborted()
          ctx.progress({ current: record.name })
          try {
            // read per record: switching the assistant off, or to another provider or model, takes effect on the next one
            const assistant = await currentAssistant()
            if (!assistant) throw new Error('The model assistant was turned off.')
            await library.learn(id, { assistant, force, signal: ctx.signal })
          } catch (error) {
            if (ctx.signal.aborted) throw error
            failed.push(`${record.name}: ${error instanceof Error ? error.message : String(error)}`)
          }
        })
        ctx.touched([id])
        ctx.progress({ filesDone: ++finished })
      }
    }
    await Promise.all(Array.from({ length: Math.min(concurrencyNow(), todo.length) }, worker))
    if (failed.length) throw new Error(`${failed.length} model(s) could not be learned:\n${failed.slice(0, 5).join('\n')}`)
  }

  /** Queues one `learn-all` backfill for every record without a finished profile (never tried, interrupted, failed for a transient reason); a no-op while one is already waiting or running. */
  function backfillLearning() {
    if (!ai.assistantReady()) return
    const open = jobs.list({ state: ['queued', 'running', 'paused'], type: 'learn-all' })
    if (open.length > 0) return
    library.needsLearning({ skipPermanent: true }).then((ids) => {
      if (ids.length > 0) runner.submit('learn-all', `Learn ${ids.length} model(s) that need it`, { backfill: true })
    }, (error) => console.error(`[weightroom] learn backfill failed: ${error}`))
  }

  const handlers: Record<JobType, JobHandler> = {
    async download(job, ctx) {
      const params = job.params as {
        ref: string
        files?: string[]
        exclude?: string[]
        recordId: string
        link?: ViewLink
        asFolder?: boolean
        /** pinned by an ensure manifest's `sha256`; checked against the installed file(s) below */
        expectedSha256?: string
        /** pickle formats allowed for this download (manifest `unsafe`, DownloadRequest `allowUnsafe`) */
        allowUnsafe?: boolean
      }
      ctx.progress({ stage: 'resolving', current: params.ref })
      const ref = parseReference(params.ref)
      const source = ref.source === 'url' ? null : sources[ref.source === 'civitai-hash' ? 'civitai' : ref.source]
      if (ref.source !== 'url' && !source) throw new Error(`Source ${ref.source} is not available.`)
      const resolution = ref.source === 'url' ? await resolveUrl(http, ref.url, params.expectedSha256, ctx.signal) : await source!.resolve(ref, ctx.signal)
      // install refuses pickles unless their files are named explicitly, so an allowed unsafe download names its selection
      const files = resolveFileSelection(resolution, params.files, params.exclude) ?? (params.allowUnsafe ? resolution.selected : undefined)
      const record = await library.install(resolution, {
        id: params.recordId, files, link: params.link, asFolder: params.asFolder, sources: { ...sources, url: urlBytes(http) }, media, progress: ctx.progress, signal: ctx.signal,
      })
      if (params.expectedSha256 && !record.files.some((f) => f.sha256 === params.expectedSha256)) {
        throw new Error(`expected sha256 ${params.expectedSha256} but the installed file(s) have ${record.files.map((f) => f.sha256).filter(Boolean).join(', ') || 'none'}`)
      }
      ctx.touched([record.id])
      queueLearn([record.id])
    },
    async verify(job, ctx) {
      const ids = (job.params.ids as string[] | 'all') ?? 'all'
      const result = await library.verify(ids, { progress: ctx.progress, signal: ctx.signal })
      ctx.touched([...result.ok, ...result.failed.map((item) => item.id)])
      if (result.failed.length) throw new Error(`${result.failed.length} model(s) failed verification: ${result.failed.slice(0, 3).map((item) => item.error).join('; ')}`)
    },
    async resync(job, ctx) {
      const ids = (job.params.ids as string[]) ?? []
      const failed: { name: string; error: string }[] = []
      ctx.progress({ filesTotal: ids.length, filesDone: 0 })
      for (const [index, id] of ids.entries()) {
        ctx.signal.throwIfAborted()
        const record = await library.get(id)
        ctx.progress({ current: record?.name ?? id, filesDone: index })
        try {
          await library.resync(id, { sources, media, signal: ctx.signal })
          ctx.touched([id])
          queueLearn([id])
        } catch (error) {
          if (ctx.signal.aborted) throw error
          failed.push({ name: record?.name ?? id, error: error instanceof Error ? error.message : String(error) })
        }
        ctx.progress({ filesDone: index + 1 })
      }
      if (failed.length) {
        throw new Error(`${failed.length} of ${ids.length} model(s) failed to resync:\n${failed.map((item) => `${item.name}: ${item.error}`).join('\n')}`)
      }
    },
    async learn(job, ctx) {
      await learnRecords((job.params.ids as string[]) ?? [], Boolean(job.params.force), ctx, job.modelIds)
    },
    async 'learn-all'(job, ctx) {
      // `force`: every learnable record again (the explicit re-learn of the library); `backfill`: leave out permanent failures
      const force = Boolean(job.params.force)
      const ids = await library.needsLearning(force ? { all: true } : job.params.backfill ? { skipPermanent: true } : {})
      await learnRecords(ids, force, ctx, job.modelIds)
    },
    async convert(job, ctx) {
      const params = job.params as { id: string; recipe: string }
      const record = await library.convert(params.id, params.recipe, { progress: ctx.progress, signal: ctx.signal })
      ctx.touched([record.id])
    },
    async register(job, ctx) {
      const record = await library.register(job.params as unknown as RegisterInput, { progress: ctx.progress, signal: ctx.signal })
      ctx.touched([record.id])
    },
    async remove(job, ctx) {
      const params = job.params as { ids?: string[]; leftovers?: string[]; force?: boolean }
      ctx.progress({ stage: 'removing', filesDone: 0, bytesDone: 0 })
      // what may go is read off the disk as it is now, not from what the page last showed
      const measurement = await storage.fresh()
      try {
        await removeStorage(home, library, measurement, params, {
          signal: ctx.signal,
          removed: (ids) => ctx.touched(ids),
          progress: (p) => ctx.progress({ stage: 'removing', current: p.current, filesDone: p.itemsDone, filesTotal: p.itemsTotal, bytesDone: p.bytesDone, bytesTotal: p.bytesTotal }),
        })
      } finally {
        storage.invalidate()
      }
    },
    async views(_job, ctx) {
      ctx.progress({ stage: 'linking' })
      const results = await library.syncViews()
      hub.publish({ type: 'views.changed', results })
      const failed = results.flatMap((result) => result.errors.map((error) => `${result.view}/${error.path}: ${error.error}`))
      if (failed.length) throw new Error(`${failed.length} view link(s) failed: ${failed.slice(0, 3).join('; ')}`)
    },
  }

  const runner = createJobRunner({
    store: jobs,
    handlers,
    // learn jobs run side by side: the assistant's own `concurrency` slots (shared by every learn job) bound the requests a provider sees
    limits: { download: Math.max(1, Number(env.WEIGHTROOM_MAX_DOWNLOADS) || 2), verify: 1, views: 1, resync: 1, learn: 64, 'learn-all': 1, convert: 1, register: 1, remove: 1 },
    publish: (job) => hub.publish({ type: 'job', job }),
    onTouched: (ids) => hub.publish({ type: 'models.changed', ids }),
  })

  const defaultDist = fromFileUrl(new URL('../../../apps/web/dist', import.meta.url))
  const webDist = env.WEIGHTROOM_WEB_DIST || defaultDist
  let hasDist = false
  try {
    hasDist = (await stat(join(webDist, 'index.html'))).isFile()
  } catch {
    hasDist = false
  }

  const app = createApp({
    token, library, sources, sourceCache, research, media, thumbs, runner, jobs, storage, usage, hub,
    keys: real.keys,
    ai,
    assistant: () => ai.assistantReady(),
    allowedHosts: list(env.WEIGHTROOM_ALLOWED_HOSTS),
    allowedOrigins: list(env.WEIGHTROOM_ALLOWED_ORIGINS),
    comfyBase: env.WEIGHTROOM_COMFY_BASE || home,
    webDist: hasDist ? webDist : null,
    frameAncestors: list(env.WEIGHTROOM_FRAME_ANCESTORS),
  })

  runner.pump()
  // models without a finished profile (never queued, interrupted, failed in a transient way) are learned on every start
  backfillLearning()
  // views are derived from the records: rebuild them on start so a changed mode, permission or crash heals itself
  library.syncViews().then((results) => {
    for (const result of results) for (const error of result.errors) console.error(`[weightroom] view ${result.view}/${error.path}: ${error.error}`)
  }, (error) => console.error(`[weightroom] view sync failed: ${error}`))

  return {
    app,
    token,
    home,
    library,
    close() {
      runner.stop()
      jobs.close()
      usage.close()
      sourceCache.close()
      research.close()
    },
  }
}

/** A counting semaphore: `run` waits for a free slot, runs `task`, and frees the slot. */
export function createSlots(size: number) {
  let free = Math.max(1, size)
  const waiting: (() => void)[] = []
  return {
    async run<T>(task: () => Promise<T>): Promise<T> {
      if (free > 0) free--
      else await new Promise<void>((resolve) => waiting.push(resolve))
      try {
        return await task()
      } finally {
        const next = waiting.shift()
        if (next) next()
        else free++
      }
    },
  }
}
