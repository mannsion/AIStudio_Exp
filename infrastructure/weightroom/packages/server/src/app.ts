import { readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { Hono, type Context } from 'hono'
import { getCookie, setCookie } from 'hono/cookie'
import { streamSSE } from 'hono/streaming'
import { serveStatic } from 'hono/bun'
import { ulid } from 'ulid'
import {
  civitaiBaseModelsForFamily, civitaiTypesToFind, claimsFromPath, classify, FAMILIES, fallbackVocabulary, fitsFor, getFamily,
  catalogQueryFromParams, cursorOfMarker, installedSourcesOf, KINDS, pageMarker, parseReference, planFor, ReferenceParseError, scopeOf, SearchQueryError, searchQueryFromParams,
  examplesRecipe, loraStrengthFor, negativePromptFor, ownSamplingKeys, samplingFor, samplingKeys, sizesFor, statedSizes, TARGETS, validateConfiguration,
  checkedNote, checkedResearchRequest, digestOptionsOf, digestParamsFromParams, modelDigest, NOTES_PAGE, notesQueryFromParams, ResearchInputError,
  variantRecipe, VARIANTS, nsfwVerdict,
} from '../../core/mod.ts'
import type { DigestOptions, LearningState, ModelSampling } from '../../core/mod.ts'
import type { ModelSizes, SizePair } from '../../core/src/sizes.ts'
import type { Scope, WeightroomConfiguration } from '../../core/src/configuration.ts'
import { byteSourceReader, inspect, readSafetensorsHeader } from '../../formats/mod.ts'
import { fileReader } from '../../formats/file.ts'
import { assertSafeLink } from '../../library/src/install.ts'
import type { JobStore, LibraryApi, LibraryQuery, MediaFetcher, RecordPatch, Source, Sources } from '../../core/src/ports.ts'
import type {
  CatalogPage, CivitaiSearchQuery, Classification, Claim, HfSearchQuery, Job, JobState, JobType, Kind, ModelDetail, ModelRecord, ModelResearch,
  ModelScopeSearchQuery, NotesPage, NotesSummary, Reference, RemoteFile, ResearchNote, ResearchResults, Resolution, SearchHit, SearchPage, SearchQuery,
  SourceCallOptions, SourceId, SourcePage, SourceVocabulary, Target,
} from '../../core/src/types.ts'
import { createLoginCodes, forwardedPrefix, hostAllowed, originAllowed, SESSION_COOKIE, tokensEqual } from './auth.ts'
import type {
  ApiError, ClearedJobs, ComfyEntry, DownloadRequest, EnsureRequest, EnsureResponse, Health, UsageRequest, UsageResponse, InstalledSources, ModelPage, ModelView, ResolvePreview,
  RegisterRequest, RegisterResponse, RemovalPlan, RemovalRequest, ResolveRequest, StorageReport, Taxonomy, TensorsResponse, VariantResponse, VariantsResponse, ViewModeRequest,
} from './contract.ts'
import { API_VERSION } from './contract.ts'
import { aiRoutes } from './ai-routes.ts'
import { AiInputError, AiNotFound, type AiService } from './ai.ts'
import { ensureItem } from './ensure.ts'
import type { EventHub } from './events.ts'
import { Conflict, NotFound, type JobRunner } from './jobs.ts'
import type { createThumbCache } from './thumbs.ts'
import type { SourceCache } from './source-cache.ts'
import type { ResearchStore } from './research.ts'
import { viewStatus } from './views.ts'
import type { Storage } from './storage.ts'
import { recordsLoaded, type Usage } from './usage.ts'
import { planRemoval, scopeReport, StorageRequestError } from '../../library/mod.ts'

export const VERSION = '0.1.0'

export type AppDeps = {
  token: string
  library: LibraryApi
  sources: Sources
  /** the source cache the sources answer through: its local catalog of every model seen (GET /api/catalog) */
  sourceCache: Pick<SourceCache, 'catalog' | 'items'>
  /** research notes about remote models (`<home>/state/research.sqlite`) */
  research: Omit<ResearchStore, 'close'>
  media: MediaFetcher
  thumbs: ReturnType<typeof createThumbCache>
  runner: JobRunner
  jobs: JobStore
  /** the disk-use measurement of the home (GET /api/storage) */
  storage: Storage
  /** when a host last asked for each model (stamped by /api/ensure) */
  usage: Pick<Usage, 'touch'>
  hub: EventHub
  keys: { hf: boolean; civitai: boolean; modelscope?: boolean }
  /** the AI providers and the model assistant's settings (`state/ai.json`, `state/ai-secrets.json`) */
  ai: AiService
  /** whether the model assistant is on and usable right now (read live: switching it applies at once); learn jobs are queued only then */
  assistant: () => boolean
  /** extra Host names accepted besides loopback (e.g. the compose service name) */
  allowedHosts: string[]
  /** browser origins allowed to make cookie-authenticated writes (besides the server itself) */
  allowedOrigins: string[]
  /** the path ComfyUI sees for this home (for the extra_model_paths snippet) */
  comfyBase: string
  /** built web UI, served at / when present */
  webDist: string | null
  /** origins allowed to show the UI in an iframe besides the same origin (e.g. AIStudio without Traefik) */
  frameAncestors: string[]
}

class BadRequest extends Error {}

function fail(c: Context, status: 400 | 401 | 403 | 404 | 409 | 500 | 502, code: string, message: string) {
  return c.json<ApiError>({ error: { code, message } }, status)
}

const SOURCES: SourceId[] = ['civitai', 'hf', 'modelscope']

/** `refresh=1` (or `true`) asks the source again however fresh the source cache's answer is. */
const refreshOf = (url: URL): SourceCallOptions => ({ refresh: ['1', 'true'].includes(url.searchParams.get('refresh') ?? '') })
const SAFE_SEGMENT = /^[A-Za-z0-9._-]{1,200}$/

/** A hit with what the research notes say of its model (`summaries` keys are `source:id`), when they say anything. */
function withNotes(hit: SearchHit, notes: Map<string, NotesSummary>): SearchHit {
  const summary = notes.get(`${hit.source}:${hit.id}`)
  return summary ? { ...hit, notes: summary } : hit
}

export function createApp(deps: AppDeps) {
  const { library, sources, runner, hub } = deps
  const app = new Hono()

  // --- Host configuration (docs/design.md: PUT /api/configure) --------------------------------
  // Persisted in weightroom.json beside the view modes (library/src/config.ts), so it survives
  // restarts and is visible to anything else opening this home (the CLI). Every scoped endpoint
  // below reads the current `scope()`.
  let configuration: WeightroomConfiguration = library.config.hostConfiguration ?? {}
  let scope: Scope = scopeOf(configuration)

  async function setConfiguration(next: WeightroomConfiguration) {
    configuration = next
    scope = scopeOf(configuration)
    await library.setHostConfiguration(configuration)
    deps.storage.invalidate() // Storage's hostWants follows the configuration
    hub.publish({ type: 'configuration.changed', configuration })
  }

  /** `all=true` on a scoped endpoint bypasses the configured scope (the CLI, a UI "Show all"). */
  function scopeFor(c: Context): Scope {
    return c.req.query('all') === 'true' ? scopeOf({}) : scope
  }

  // --- Guards -------------------------------------------------------------------------------
  const frameAncestors = ["'self'", ...deps.frameAncestors].join(' ')
  app.use('*', async (c, next) => {
    if (!hostAllowed(c.req.header('host') ?? null, deps.allowedHosts)) return fail(c, 403, 'forbidden_host', 'Unrecognized Host header.')
    await next()
    // The UI may be framed by the app that hosts it (same origin through a proxy, or listed origins), nobody else.
    c.header('Content-Security-Policy', `frame-ancestors ${frameAncestors}`)
    c.header('X-Content-Type-Options', 'nosniff')
  })

  const codes = createLoginCodes(deps.token)
  /** how long a browser sign-in lasts; without it the cookie died with the browser and every later write failed */
  const SESSION_DAYS = 30
  app.get('/auth', (c) => {
    // a single-use code from `weightroom ui` (preferred), or the token itself
    if (!codes.redeem(c.req.query('code')) && !tokensEqual(c.req.query('token'), deps.token)) {
      return fail(c, 401, 'unauthorized', 'This login link is invalid or expired. Get a fresh one with `weightroom ui`.')
    }
    // Behind a proxy prefix (/weightroom) the cookie stays scoped to it; the redirect is relative so it lands on the UI either way.
    setCookie(c, SESSION_COOKIE, deps.token, { httpOnly: true, sameSite: 'Strict', maxAge: SESSION_DAYS * 24 * 60 * 60, path: `${forwardedPrefix(c.req.header('x-forwarded-prefix'))}/` })
    if (c.req.header('accept')?.includes('application/json')) return c.json({ ok: true })
    return c.redirect('./')
  })

  app.use('/api/*', async (c, next) => {
    if (c.req.path === '/api/health') return await next()
    const bearer = c.req.header('authorization')?.replace(/^Bearer\s+/i, '')
    if (tokensEqual(bearer, deps.token)) return await next()
    if (tokensEqual(getCookie(c, SESSION_COOKIE), deps.token)) {
      if (c.req.method !== 'GET' && c.req.method !== 'HEAD' && !originAllowed(c.req.header('origin') ?? null, c.req.header('host') ?? null, deps.allowedOrigins)) {
        return fail(c, 403, 'forbidden_origin', 'Cross-origin request refused.')
      }
      return await next()
    }
    return fail(c, 401, 'unauthorized', 'Missing or invalid token. Open the link printed by `weightroom ui`, or send Authorization: Bearer <state/api.token>.')
  })

  app.onError((error, c) => {
    if (error instanceof ReferenceParseError || error instanceof BadRequest || error instanceof SearchQueryError || error instanceof ResearchInputError || error instanceof AiInputError) {
      return fail(c, 400, 'bad_request', error.message)
    }
    if (error instanceof NotFound || error instanceof AiNotFound) return fail(c, 404, 'not_found', error.message)
    if (error instanceof Conflict) return fail(c, 409, 'conflict', error.message)
    const status = (error as { status?: unknown }).status
    if (typeof status === 'number' && status >= 400) return fail(c, 502, 'upstream', error.message)
    console.error('[weightroom]', error)
    return fail(c, 500, 'internal', error instanceof Error ? error.message : String(error))
  })

  // --- Status and taxonomy -------------------------------------------------------------------
  app.get('/api/health', async (c) => {
    const page = await library.list({ limit: 0 })
    return c.json<Health>({ ok: true, version: VERSION, api: API_VERSION, home: library.home, keys: deps.keys, assistant: deps.assistant(), models: page.total, jobs: runner.counts() })
  })

  app.put('/api/configure', async (c) => {
    const body = await c.req.json<WeightroomConfiguration>().catch(() => null)
    if (!body || typeof body !== 'object') throw new BadRequest('A configuration body is required.')
    const errors = validateConfiguration(body)
    if (errors.length) throw new BadRequest(errors.join(' '))
    await setConfiguration(body)
    return c.json<WeightroomConfiguration>(configuration)
  })

  app.get('/api/configure', (c) => c.json<WeightroomConfiguration>(configuration))

  app.route('/api/ai', aiRoutes(deps.ai))

  app.get('/api/taxonomy', (c) => {
    const s = scopeFor(c)
    return c.json<Taxonomy>({
      kinds: KINDS.filter((kind) => s.allowsKind(kind.id)),
      families: FAMILIES.filter((family) => s.allowsFamily(family.id)),
      targets: TARGETS.filter((target) => targetInScope(target, s)),
    })
  })

  // --- Remote catalog ------------------------------------------------------------------------
  // each source is searched in its own vocabulary (core/src/search.ts): `source` picks the query shape.
  // Repeated `family=`/`kind=` params are weightroom's own vocabulary, mapped into that source's terms
  // and intersected with the request's own filters and the configured scope.
  app.get('/api/search', async (c) => {
    const url = new URL(c.req.url)
    const query = searchQueryFromParams(url.searchParams)
    const s = scopeFor(c)
    const families = url.searchParams.getAll('family').filter(Boolean)
    const kinds = url.searchParams.getAll('kind').filter(Boolean) as Kind[]
    const narrowed = narrowSearchQuery(query, { families, kinds }, s)
    const source = sourceOf(narrowed.source)
    // `cursor` is a page marker of this very search (core/src/search.ts): one of another search starts this one over
    const { cursor: marker, ...asked } = narrowed
    const cursor = marker ? cursorOfMarker(narrowed, marker) : null
    const page = await source.search({ ...asked, ...(cursor ? { cursor } : {}), limit: Math.min(narrowed.limit ?? 24, 100) } as SearchQuery, c.req.raw.signal, refreshOf(url))
    const hits = page.hits.filter((hit) => s.allowsItem({ kind: hit.kind, family: hit.family, nsfw: hit.nsfw, source: narrowed.source }))
    const notes = deps.research.summaries(hits.map((hit) => ({ source: hit.source, id: hit.id })))
    return c.json<SearchPage>({
      ...page, hits: hits.map((hit) => withNotes(hit, notes)), next: page.next ? pageMarker(narrowed, page.next) : null,
      ...(marker && !cursor ? { restarted: true } : {}),
    })
  })

  app.get('/api/sources/:source/vocabulary', async (c) => {
    const source = sourceOf(c.req.param('source'))
    const vocabulary = source.vocabulary ? await source.vocabulary(c.req.raw.signal, refreshOf(new URL(c.req.url))) : fallbackVocabulary(source.id)
    return c.json(scopeVocabulary(vocabulary, scopeFor(c)))
  })

  app.get('/api/sources/:source/models/:id{.+}', async (c) => {
    return c.json(await sourceOf(c.req.param('source')).detail(c.req.param('id'), c.req.raw.signal, refreshOf(new URL(c.req.url))))
  })

  // the local catalog: every model the source cache has seen in a search or a page, searched without asking a source;
  // the configured scope applies as it does to searches
  app.get('/api/catalog', (c) => {
    const s = scopeFor(c)
    const query = catalogQueryFromParams(new URL(c.req.url).searchParams)
    const page = deps.sourceCache.catalog(query, (item) => s.allowsItem(item))
    const notes = deps.research.summaries(page.items.map((item) => ({ source: item.hit.source, id: item.hit.id })))
    return c.json<CatalogPage>({ ...page, items: page.items.map((item) => ({ ...item, hit: withNotes(item.hit, notes) })) })
  })

  // --- Research (docs/design.md: research notes) -----------------------------------------------
  // a digest is made from the model's page as the source cache has it (asking the source when it is not fresh); notes
  // are weightroom's own state. Every model is checked against the configured scope like a search hit.
  app.get('/api/research/models/:source/:id{.+}', async (c) => {
    const url = new URL(c.req.url)
    const options = digestOptionsOf(digestParamsFromParams(url.searchParams))
    return c.json<ModelResearch>(await researchOf(c.req.param('source'), c.req.param('id'), options, scopeFor(c), c.req.raw.signal, refreshOf(url)))
  })

  // many models at once: each page is asked for through the source cache and the source's own gate, all in parallel;
  // one that cannot be read says why without failing the others
  app.post('/api/research/digests', async (c) => {
    const request = checkedResearchRequest(await c.req.json().catch(() => null))
    const options = digestOptionsOf(request)
    const s = scopeFor(c)
    const signal = c.req.raw.signal
    const items = await Promise.all(request.models.map(async ({ source, id }): Promise<ResearchResults['items'][number]> => {
      try {
        return { source, id, research: await researchOf(source, id, options, s, signal, { refresh: request.refresh }) }
      } catch (error) {
        if (signal.aborted) throw error
        return { source, id, error: error instanceof Error ? error.message : String(error) }
      }
    }))
    return c.json<ResearchResults>({ items })
  })

  // notes of models outside the scope are hidden (judged by what the catalog knows of the model now, else by the note)
  app.get('/api/research/notes', (c) => {
    const s = scopeFor(c)
    const query = notesQueryFromParams(new URL(c.req.url).searchParams)
    const found = deps.research.find(query)
    const models = deps.sourceCache.items(found.map((note) => ({ source: note.source, id: note.modelId })))
    const visible = found.flatMap((note) => {
      const model = models.get(`${note.source}:${note.modelId}`) ?? null
      const facts = model?.hit ?? note
      return s.allowsItem({ source: note.source, kind: facts.kind, family: facts.family, nsfw: facts.nsfw }) ? [{ ...note, model }] : []
    })
    const limit = query.limit ?? NOTES_PAGE.limit
    const offset = query.offset ?? 0
    return c.json<NotesPage>({ items: visible.slice(offset, offset + limit), total: visible.length, next: offset + limit < visible.length ? offset + limit : null })
  })

  // the model's page is read first (through the source cache): the model must exist and be in scope, a version must be
  // one of its own, and the note keeps its name, kind, family and NSFW flag
  app.put('/api/research/notes', async (c) => {
    const input = checkedNote(await c.req.json().catch(() => null))
    const detail = await sourceOf(input.source).detail(input.modelId, c.req.raw.signal)
    refusePageOutOfScope(detail, scopeFor(c))
    if (input.versionId && !detail.versions.some((version) => version.id === input.versionId)) {
      throw new BadRequest(`Version ${input.versionId} is not one of ${detail.name}'s versions.`)
    }
    const model = { id: detail.id, name: detail.name, kind: detail.kind, family: detail.family, nsfw: detail.nsfw }
    return c.json<ResearchNote>(deps.research.save(input, model))
  })

  app.delete('/api/research/notes/:id', (c) => {
    if (!deps.research.remove(c.req.param('id'))) throw new NotFound('No such note.')
    return c.json({ ok: true as const })
  })

  app.post('/api/resolve', async (c) => {
    const body = await c.req.json<ResolveRequest>()
    if (!body?.ref?.trim()) throw new BadRequest('A reference is required.')
    const ref = parseReference(body.ref.trim())
    const source = sourceOf(ref.source === 'civitai-hash' ? 'civitai' : ref.source)
    const resolution = await source.resolve(ref, c.req.raw.signal)
    // the files the person picked: the preflight and the fits describe them, not the source's default
    if (Array.isArray(body.files)) {
      const offered = new Set(resolution.files.map((file) => file.path))
      resolution.selected = body.files.filter((path) => typeof path === 'string' && offered.has(path))
    }
    const installed: Record<string, string> = {}
    for (const file of resolution.files) {
      if (!file.sha256) continue
      const record = await library.findBySha256(file.sha256)
      if (record) installed[file.path] = record.id
    }
    const classification = await preflight(source, resolution, c.req.raw.signal)
    if (classification) {
      resolution.kind = classification.kind
      resolution.family = classification.family
    }
    const main = mainFile(resolution)
    const fits = resolution.kind
      ? fitsFor({ kind: resolution.kind, family: resolution.family, format: classification?.format ?? main?.format ?? 'safetensors', precision: classification?.precision?.dominant ?? main?.precisionHint ?? null })
      : []
    return c.json<ResolvePreview>({ resolution, installed, fits, ...(classification ? { classification } : {}) })
  })

  // --- Jobs ------------------------------------------------------------------------------------
  app.post('/api/downloads', async (c) => {
    const body = await c.req.json<DownloadRequest>()
    if (!body?.ref?.trim()) throw new BadRequest('A reference is required.')
    const ref = parseReference(body.ref.trim())
    if (body.link) {
      try {
        assertSafeLink(body.link)
      } catch (error) {
        throw new BadRequest(error instanceof Error ? error.message : String(error))
      }
    }
    await refuseOutOfScope(ref, scopeFor(c), c.req.raw.signal)
    // the same download already waiting or running is that job, never a second copy (a double click, two open tabs)
    const params = downloadParams(body)
    const pending = deps.jobs.list({ type: 'download', state: ['queued', 'running', 'paused'] }).find((job) => sameDownload(job, params))
    if (pending) return c.json(pending, 200)
    const title = body.title?.trim().slice(0, 200) || `Download ${body.ref.trim()}`
    return c.json(runner.submit('download', title, { ...params, recordId: ulid() }), 201)
  })

  // a converted copy of an installed model (core/src/variants.ts): the one already made, else the convert job for it (one
  // per model and recipe at a time), else why it cannot be made. Scoped like the model it converts.
  app.post('/api/models/:id/variants', async (c) => {
    const body = await c.req.json<{ recipe?: unknown }>().catch(() => null)
    const recipe = typeof body?.recipe === 'string' ? body.recipe : ''
    if (!variantRecipe(recipe)) throw new BadRequest(`There is no conversion "${recipe}".`)
    const record = await requireRecord(c.req.param('id'), scopeFor(c))
    const same = (job: Job) => job.params.id === record.id && job.params.recipe === recipe
    // a copy whose job still runs is not made yet: its record is written before its file is linked into the views
    const pending = deps.jobs.list({ type: 'convert', state: ['queued', 'running', 'paused'] }).find(same)
    const format = variantRecipe(recipe)!.label
    if (pending) return c.json<VariantResponse>({ state: 'converting', job: pending, format })
    const made = await library.variantOf(record.id, recipe)
    if (made) {
      deps.usage.touch([made.id, record.id]) // a copy AIStudio runs shows when it was last asked for, and so does its source
      return c.json<VariantResponse>({ state: 'present', record: { id: made.id, links: made.links } })
    }
    // a failed conversion is not started again on every request: removing its job from the list tries again
    const failed = deps.jobs.list({ type: 'convert', state: ['failed'] }).find(same)
    if (failed) return c.json<VariantResponse>({ state: 'unsupported', reason: `Its conversion failed (${failed.error ?? 'no reason given'}); remove that job from the jobs list to try again.` })
    const problem = await library.conversionProblem(record.id, recipe, c.req.raw.signal)
    if (problem) return c.json<VariantResponse>({ state: 'unsupported', reason: problem })
    const job = runner.submit('convert', `Convert ${record.name} (${format})`, { id: record.id, recipe })
    return c.json<VariantResponse>({ state: 'converting', job, format }, 201)
  })

  // the conversions the library can make (core/src/variants.ts): what a host asks `POST /api/models/:id/variants` for, and which families and layers each covers
  app.get('/api/variants', (c) => c.json<VariantsResponse>({
    variants: Object.entries(VARIANTS).map(([id, recipe]) => ({
      id, label: recipe.label, description: recipe.description, suffix: recipe.suffix,
      families: Object.entries(recipe.families).map(([family, entry]) => ({ family, kinds: entry.kinds, layers: entry.layers })),
    })),
  }))

  app.post('/api/ensure', async (c) => {
    const body = await c.req.json<EnsureRequest>()
    if (!Array.isArray(body?.models) || body.models.length === 0) throw new BadRequest('models must be a non-empty array.')
    const dryRun = Boolean(body.dryRun)
    const pendingDownloads = deps.jobs.list({ type: 'download', state: ['queued', 'running', 'paused'] })
    const items: EnsureResponse['items'] = []
    for (const item of body.models) {
      try {
        items.push(
          await ensureItem(item, {
            library,
            dryRun,
            pendingDownloads,
            start: (started) => {
              const title = started.title?.trim().slice(0, 200) || `Download ${started.link.name}`
              const job = runner.submit('download', title, { ...downloadParams({ ...started, ref: started.ref! }), recordId: ulid() })
              return Promise.resolve({ jobId: job.id })
            },
          }),
        )
      } catch (error) {
        throw new BadRequest(error instanceof Error ? error.message : String(error))
      }
    }
    deps.usage.touch(items.flatMap((item) => (item.modelId && ['present', 'linked', 'linkable'].includes(item.state) ? [item.modelId] : [])))
    return c.json<EnsureResponse>({ items })
  })

  // the model files a host's workflows loaded (names as ComfyUI loaders take them): stamps what they match as asked for, so Storage
  // does not call a model unused that is picked in a session, a LoRA, a VAE, or a converted copy an engine runs
  app.post('/api/usage', async (c) => {
    const body = await c.req.json<UsageRequest>().catch(() => null)
    const names = body?.names
    if (!Array.isArray(names) || names.length > 200 || !names.every((name) => typeof name === 'string' && name.length > 0 && name.length <= 300)) {
      throw new BadRequest('names must be a list of at most 200 file names, each 1 to 300 characters.')
    }
    const ids = recordsLoaded(await library.allRecords(), names)
    if (ids.length) {
      deps.usage.touch(ids)
      deps.storage.invalidate()
    }
    return c.json<UsageResponse>({ matched: ids.length })
  })

  // --- Storage ---------------------------------------------------------------------------------
  /** A removal request's shape: record ids and leftover paths as text lists, `force` a boolean; nothing selected is refused. */
  async function removalRequest(c: Context): Promise<RemovalRequest> {
    const body = await c.req.json<RemovalRequest>().catch(() => null)
    const texts = (value: unknown) => value === undefined || (Array.isArray(value) && value.every((item) => typeof item === 'string' && item.length > 0 && item.length <= 1000))
    if (!body || typeof body !== 'object' || !texts(body.ids) || !texts(body.leftovers)) throw new BadRequest('ids and leftovers must be lists of text.')
    if (body.force !== undefined && typeof body.force !== 'boolean') throw new BadRequest('force must be true or false.')
    if (!(body.ids?.length || body.leftovers?.length)) throw new BadRequest('Name at least one model or leftover to remove.')
    return body
  }
  const planOf = (measurement: Parameters<typeof planRemoval>[0], request: RemovalRequest): RemovalPlan => {
    try {
      return planRemoval(measurement, request.ids ?? [], request.leftovers ?? [])
    } catch (error) {
      if (error instanceof StorageRequestError) throw new BadRequest(error.message)
      throw error
    }
  }

  app.get('/api/storage', async (c) => {
    const s = scopeFor(c)
    const measurement = await deps.storage.measure(['1', 'true'].includes(c.req.query('refresh') ?? ''))
    if (!s.scoped && s.nsfwAllowed) return c.json<StorageReport>(measurement.report)
    // the scope hides records the way /api/models does: the ones it takes are listed, the others counted in `hidden`
    const page = await library.list({ limit: Number.MAX_SAFE_INTEGER })
    const allowed = new Set(page.items.filter((item) => s.allowsItem({ kind: item.kind, family: item.family, format: item.format, nsfw: item.nsfw })).map((item) => item.id))
    return c.json<StorageReport>(scopeReport(measurement, (id) => allowed.has(id)).report)
  })

  app.post('/api/storage/plan', async (c) => c.json<RemovalPlan>(planOf(await deps.storage.measure(), await removalRequest(c))))

  app.post('/api/storage/remove', async (c) => {
    const request = await removalRequest(c)
    const plan = planOf(await deps.storage.measure(), request)
    if (plan.pinned.length && !request.force) {
      const names = plan.items.filter((item) => item.pinned).map((item) => `${item.name}${item.version ? ` ${item.version}` : ''} (${item.uses.filter((use) => use.pinned).map((use) => use.by).join(', ')})`)
      throw new Conflict(`The host needs ${names.join('; ')}. Removing it is refused unless forced.`)
    }
    const part = (count: number, one: string, many: string) => (count ? [`${count} ${count === 1 ? one : many}`] : [])
    const title = `Remove ${[...part(plan.items.length, 'model', 'models'), ...part(plan.leftovers.length, 'leftover', 'leftovers')].join(' and ')}`
    return c.json(runner.submit('remove', title, { ids: request.ids ?? [], leftovers: request.leftovers ?? [], force: Boolean(request.force) }), 201)
  })

  app.get('/api/jobs', (c) => {
    const states = c.req.query('state')?.split(',').filter(Boolean) as JobState[] | undefined
    return c.json(deps.jobs.list({ state: states, type: (c.req.query('type') as JobType) || undefined }))
  })
  app.get('/api/jobs/:id', (c) => {
    const job = deps.jobs.get(c.req.param('id'))
    if (!job) throw new NotFound('No such job.')
    return c.json(job)
  })
  app.post('/api/jobs/:id/:action{pause|resume|cancel}', (c) => {
    const id = c.req.param('id')
    const action = c.req.param('action') as 'pause' | 'resume' | 'cancel'
    return c.json(runner[action](id))
  })
  // finished jobs off the list at once (Downloads' Clear finished; default done and cancelled): the models they installed stay
  app.delete('/api/jobs', (c) => {
    const asked = (c.req.queries('state') ?? []).flatMap((value) => value.split(',')).filter(Boolean) as JobState[]
    const removed = runner.clear(asked.length ? asked : ['done', 'cancelled'])
    for (const id of removed) hub.publish({ type: 'job.removed', id })
    return c.json<ClearedJobs>({ removed })
  })
  app.delete('/api/jobs/:id', (c) => {
    runner.remove(c.req.param('id'))
    hub.publish({ type: 'job.removed', id: c.req.param('id') })
    return c.json({ ok: true })
  })

  // --- Library ---------------------------------------------------------------------------------
  app.get('/api/models', async (c) => {
    const s = scopeFor(c)
    const query = libraryQuery(c)
    if (!s.scoped && s.nsfwAllowed) {
      const page = await library.list(query)
      return c.json<ModelPage>({ ...page, items: page.items.map((item) => (item.preview ? { ...item, preview: mediaUrl(item.preview) } : item)) })
    }
    // the scope hides records before pagination, so fetch unfiltered and slice ourselves
    const offset = query.offset ?? 0
    const limit = query.limit ?? 60
    const all = await library.list({ ...query, offset: 0, limit: Number.MAX_SAFE_INTEGER })
    const allowed = all.items.filter((item) => s.allowsItem({ kind: item.kind, family: item.family, format: item.format, nsfw: item.nsfw }))
    const items = allowed.slice(offset, offset + limit)
    return c.json<ModelPage>({ items: items.map((item) => (item.preview ? { ...item, preview: mediaUrl(item.preview) } : item)), total: allowed.length, facets: all.facets })
  })

  app.get('/api/installed', async (c) => {
    const s = scopeFor(c)
    const page = await library.list({ limit: Number.MAX_SAFE_INTEGER })
    const items = page.items.filter((item) => s.allowsItem({ kind: item.kind, family: item.family, format: item.format, nsfw: item.nsfw }))
    return c.json<InstalledSources>(installedSourcesOf(items))
  })

  app.get('/api/models/:id', async (c) => c.json(await modelView(await requireRecord(c.req.param('id'), scopeFor(c)))))

  app.patch('/api/models/:id', async (c) => {
    const patch = await c.req.json<RecordPatch>()
    const record = await library.update(c.req.param('id'), pickPatch(patch))
    hub.publish({ type: 'models.changed', ids: [record.id] })
    return c.json(await modelView(record))
  })

  app.delete('/api/models/:id', async (c) => {
    const id = c.req.param('id')
    await requireRecord(id)
    await library.remove(id, { files: c.req.query('files') !== 'false' })
    hub.publish({ type: 'models.changed', ids: [id] })
    return c.json({ ok: true })
  })

  // the tensor names, dtypes and shapes of a model's safetensors files, read from their headers only (never the weights); a file that cannot be read now (a drive not mounted) is left out
  app.get('/api/models/:id/tensors', async (c) => {
    const record = await requireRecord(c.req.param('id'), scopeFor(c))
    const files: TensorsResponse['files'] = []
    for (const file of record.files) {
      if (file.role !== 'model' || file.format !== 'safetensors') continue
      const reader = await fileReader(library.resolvePath(file.path)).catch(() => null)
      if (!reader) continue
      try {
        const header = await readSafetensorsHeader(reader, c.req.raw.signal)
        const inspection = await inspect(reader, c.req.raw.signal)
        files.push({ name: file.name, path: file.path, format: file.format, precision: inspection.precision?.dominant ?? null, metadata: header.metadata, tensors: header.tensors })
      } finally {
        reader.close()
      }
    }
    return c.json<TensorsResponse>({ files })
  })

  app.get('/api/models/:id/card', async (c) => {
    const record = await requireRecord(c.req.param('id'))
    if (!record.card) throw new NotFound('This model has no card.')
    const text = await readFile(library.resolvePath(record.card), 'utf8')
    return c.body(text, 200, { 'content-type': 'text/markdown; charset=utf-8' })
  })

  app.post('/api/models/:id/resync', async (c) => {
    const record = await requireRecord(c.req.param('id'))
    const updated = await library.resync(record.id, { sources, media: deps.media, signal: c.req.raw.signal })
    hub.publish({ type: 'models.changed', ids: [record.id] })
    queueLearn([record.id])
    return c.json(await modelView(updated))
  })

  // the assistant reads the model's page and keeps a profile on the record; `force` learns even when nothing changed
  app.post('/api/models/:id/learn', async (c) => {
    const record = await requireRecord(c.req.param('id'))
    if (!deps.assistant()) throw new Conflict('The model assistant is off or not set up (Settings › AI providers).')
    return c.json(runner.submit('learn', `Learn ${record.name}`, { ids: [record.id], force: true }), 201)
  })

  // every record without a finished profile (failed ones included); `?force=1` learns every model again, finished ones too
  app.post('/api/learn', async (c) => {
    if (!deps.assistant()) throw new Conflict('The model assistant is off or not set up (Settings › AI providers).')
    const force = ['1', 'true'].includes(c.req.query('force') ?? '')
    return c.json(runner.submit('learn-all', force ? 'Learn every model again' : 'Learn every model that needs it', force ? { force: true } : {}), 201)
  })

  // a LoRA forged in AIStudio, waiting in <home>/inbox/ (library/src/register.ts): the one way a model enters but a download
  app.post('/api/models/local', async (c) => {
    const body = await c.req.json<Partial<RegisterRequest>>().catch(() => null)
    if (!body || typeof body.file !== 'string' || !body.file.trim()) throw new BadRequest('file must be a path under the inbox.')
    if (body.via !== undefined && body.via !== 'forge' && body.via !== 'merge') throw new BadRequest('via must be forge or merge.')
    const merge = body.via === 'merge'
    if (merge && !(['checkpoint', 'diffusion-model', 'text-encoder', 'vae', 'lora'] as string[]).includes(body.kind ?? '')) throw new BadRequest('A merge makes a checkpoint, diffusion-model, text-encoder, vae or lora.')
    if (!merge && body.kind !== undefined && body.kind !== 'lora') throw new BadRequest('Only LoRAs can be registered.')
    if (typeof body.name !== 'string' || !body.name.trim()) throw new BadRequest('name is required.')
    if (typeof body.family !== 'string' || !getFamily(body.family)) throw new BadRequest(`Unknown family "${String(body.family)}".`)
    if (!Array.isArray(body.parents)) throw new BadRequest('parents must be a list.')
    if (body.media !== undefined && !Array.isArray(body.media)) throw new BadRequest('media must be a list.')
    if (merge) {
      // what the base parent's page shows (its effective sizes and sampling) is what the merge inherits
      const inherited = body.inherited ?? await inheritedFrom(body.parents as { record?: string; sha256?: string; role?: string }[])
      const job = runner.submit('register', `Register ${body.name.trim().slice(0, 150)}`, { ...body, via: 'merge', inherited })
      return c.json<RegisterResponse>({ job }, 201)
    }
    const job = runner.submit('register', `Register ${body.name.trim().slice(0, 150)}`, { ...body, kind: 'lora' })
    return c.json<RegisterResponse>({ job }, 201)
  })

  app.post('/api/models/resync', async (c) => {
    const all = await library.list({ limit: Number.MAX_SAFE_INTEGER })
    // a model made here (source 'local') or a bare URL has no remote to resync from
    const ids = all.items.filter((item) => item.source === 'civitai' || item.source === 'hf' || item.source === 'modelscope').map((item) => item.id)
    return c.json(runner.submit('resync', `Resync ${ids.length} model(s)`, { ids }), 201)
  })

  app.get('/api/models/:id/page', async (c) => {
    const record = await requireRecord(c.req.param('id'))
    if (!record.page) throw new NotFound('This model has no stored page yet; resync it first.')
    const text = await readFile(library.resolvePath(record.page), 'utf8')
    return c.body(text, 200, { 'content-type': 'application/json; charset=utf-8' })
  })

  app.get('/api/media/:id/:file', async (c) => {
    const id = c.req.param('id')
    const file = c.req.param('file')
    if (!SAFE_SEGMENT.test(id) || !SAFE_SEGMENT.test(file)) throw new BadRequest('Bad media path.')
    const path = library.resolvePath(`media/${id}/${file}`)
    let bytes: Uint8Array
    try {
      bytes = new Uint8Array(await readFile(path))
    } catch {
      throw new NotFound('No such media.')
    }
    return c.body(bytes as Uint8Array<ArrayBuffer>, 200, { 'content-type': contentTypeOf(file), 'cache-control': 'private, max-age=86400' })
  })

  app.get('/api/thumb', async (c) => {
    const url = c.req.query('url')
    if (!url) throw new BadRequest('url is required.')
    const image = await deps.thumbs.get(url, c.req.raw.signal)
    return c.body(image.bytes as Uint8Array<ArrayBuffer>, 200, { 'content-type': image.contentType, 'cache-control': 'private, max-age=604800' })
  })

  // --- Maintenance ------------------------------------------------------------------------------
  app.post('/api/verify', async (c) => {
    const body = await c.req.json<{ ids?: string[] }>().catch(() => ({} as { ids?: string[] }))
    return c.json(runner.submit('verify', body.ids?.length ? `Verify ${body.ids.length} model(s)` : 'Verify the library', { ids: body.ids ?? 'all' }), 201)
  })

  app.get('/api/views', async (c) => c.json(await viewStatus(library, deps.comfyBase)))

  app.post('/api/views/sync', async (c) => {
    const results = await library.syncViews()
    hub.publish({ type: 'views.changed', results })
    return c.json(results)
  })

  app.put('/api/views/:view{comfyui|llm}', async (c) => {
    const view = c.req.param('view') as 'comfyui' | 'llm'
    const body = await c.req.json<ViewModeRequest>()
    if (body?.mode !== 'symlink' && body?.mode !== 'hardlink') throw new BadRequest('mode must be symlink or hardlink.')
    const results = await library.setViewModes({ [view]: body.mode })
    hub.publish({ type: 'views.changed', results })
    return c.json(results)
  })

  // --- Consumers ---------------------------------------------------------------------------------
  app.get('/api/targets', (c) => c.json(TARGETS.filter((target) => targetInScope(target, scopeFor(c)))))

  app.get('/api/targets/:id{.+}/plan', async (c) => {
    const target = TARGETS.find((item) => item.id === c.req.param('id'))
    if (!target || !targetInScope(target, scopeFor(c))) throw new NotFound('No such target.')
    const page = await library.list({ limit: 100000 })
    return c.json(planFor(target, page.items.map((item) => ({ id: item.id, name: item.name, kind: item.kind, family: item.family, format: item.format }))))
  })

  app.get('/api/comfyui/:folder', async (c) => {
    const folder = c.req.param('folder')
    const page = await library.list({ view: 'comfyui', limit: 100000 })
    const entries: ComfyEntry[] = []
    for (const item of page.items) {
      for (const link of item.links) {
        if (link.view !== 'comfyui' || link.folder !== folder) continue
        entries.push({ name: link.name, modelId: item.id, kind: item.kind, family: item.family, triggerWords: item.triggerWords, ...(item.preview ? { preview: mediaUrl(item.preview) } : {}) })
      }
    }
    entries.sort((a, b) => a.name.localeCompare(b.name))
    return c.json(entries)
  })

  // --- Events -------------------------------------------------------------------------------------
  app.get('/api/events', (c) => streamSSE(c, async (stream) => {
    const queue: string[] = []
    let wake: (() => void) | null = null
    const unsubscribe = hub.subscribe((event) => {
      if (queue.length > 500) queue.shift()
      queue.push(JSON.stringify(event))
      wake?.()
    })
    stream.onAbort(() => {
      unsubscribe()
      wake?.()
    })
    queue.push(JSON.stringify({ type: 'connected' }))
    for (const job of deps.jobs.list({ state: ['queued', 'running', 'paused'] })) queue.push(JSON.stringify({ type: 'job', job }))
    try {
      while (!stream.aborted) {
        while (queue.length) await stream.writeSSE({ data: queue.shift()! })
        await Promise.race([new Promise<void>((done) => { wake = done }), stream.sleep(15000)])
        wake = null
        if (!queue.length && !stream.aborted) await stream.write(': keep-alive\n\n')
      }
    } finally {
      unsubscribe()
    }
  }))

  // --- Web UI -----------------------------------------------------------------------------------
  if (deps.webDist) {
    const root = deps.webDist
    // Vite fingerprints assets, so they never change; the shell and other files revalidate so a new build shows at once
    app.use('/assets/*', serveStatic({ root, onFound: (_path, c) => c.header('cache-control', 'public, max-age=31536000, immutable') }))
    app.get('*', async (c, next) => {
      if (c.req.path.startsWith('/api/')) return await next()
      const candidate = join(root, c.req.path)
      try {
        const info = await stat(candidate)
        if (info.isFile() && candidate.startsWith(root)) return c.body(new Uint8Array(await readFile(candidate)) as Uint8Array<ArrayBuffer>, 200, { 'content-type': contentTypeOf(candidate), 'cache-control': 'no-cache' })
      } catch {
        // fall through to the app shell
      }
      return c.html(await readFile(join(root, 'index.html'), 'utf8'), 200, { 'cache-control': 'no-cache' })
    })
  } else {
    app.get('/', (c) => c.text('weightroom API. The web UI is not built (bun run web:build).'))
  }

  app.notFound((c) => fail(c, 404, 'not_found', 'Not found.'))

  // --- Helpers ----------------------------------------------------------------------------------
  function sourceOf(id: string) {
    if (!SOURCES.includes(id as SourceId)) throw new BadRequest(`Unknown source "${id}".`)
    const source = sources[id as SourceId]
    if (!source) throw new BadRequest(`Source "${id}" is not available.`)
    return source
  }

  /** A model's digest, from its page through the source cache, and every note about it; 409 when the page is outside the scope. */
  async function researchOf(sourceId: string, id: string, options: DigestOptions, s: Scope, signal: AbortSignal, call?: SourceCallOptions): Promise<ModelResearch> {
    const detail = await sourceOf(sourceId).detail(id, signal, call)
    refusePageOutOfScope(detail, s)
    return { digest: modelDigest(detail, options), notes: deps.research.forModel(detail.source, detail.id) }
  }

  /** 409s a model page the scope would hide from a search (bypassed by `all=true`, see scopeFor). */
  function refusePageOutOfScope(detail: ModelDetail, s: Scope): void {
    if (!s.allowsItem({ source: detail.source, kind: detail.kind, family: detail.family, nsfw: detail.nsfw })) {
      throw new Conflict(`${detail.name} is outside the configured scope.`)
    }
  }

  /** 409s a download whose resolved kind and family no configured rule takes (bypassed by `all=true`, see scopeFor). */
  async function refuseOutOfScope(ref: Reference, s: Scope, signal: AbortSignal): Promise<void> {
    if (!s.scoped) return
    const sourceId = ref.source === 'civitai-hash' ? 'civitai' : ref.source
    const resolution = await sourceOf(sourceId).resolve(ref, signal)
    if (!s.allowsItem({
      kind: resolution.kind,
      family: resolution.family,
      source: sourceId === 'civitai' || sourceId === 'hf' || sourceId === 'modelscope' ? sourceId : undefined,
    })) {
      throw new Conflict(`${resolution.kind ?? 'This model'}${resolution.family ? ` of "${resolution.family}"` : ''} is outside the configured scope.`)
    }
  }

  async function requireRecord(id: string, s?: Scope): Promise<ModelRecord> {
    const record = await library.get(id)
    if (!record) throw new NotFound('No such model.')
    if (s) {
      const kind = record.overrides.kind ?? record.classification.kind
      const family = record.overrides.family ?? record.classification.family
      if (!s.allowsItem({ kind, family, format: record.classification.format, nsfw: nsfwVerdict(nsfwInput(record)).nsfw })) throw new NotFound('No such model.')
    }
    return record
  }

  /** `GET /api/models/:id/page`'s stored JSON, memoized per `${id}:${updatedAt}`; a missing or broken page just means no card evidence for sizes. */
  const pageCache = new Map<string, SourcePage | null>()
  async function pageFor(record: ModelRecord): Promise<SourcePage | null> {
    if (!record.page) return null
    const key = `${record.id}:${record.updatedAt}`
    if (pageCache.has(key)) return pageCache.get(key) ?? null
    let page: SourcePage | null = null
    try {
      page = JSON.parse(await readFile(library.resolvePath(record.page), 'utf8')) as SourcePage
    } catch {
      page = null
    }
    pageCache.set(key, page)
    return page
  }

  /** Queues a `learn` job for records that just changed (install and resync); a no-op without the assistant. Learning never blocks the change itself. */
  function queueLearn(ids: string[]) {
    if (!deps.assistant() || ids.length === 0) return
    runner.submit('learn', `Learn ${ids.length} model(s)`, { ids })
  }

  /** The keys a record is looked up by in the base-model tables (`samplingKeys`), from its source, `baseModel` and its page's base models. */
  async function lookupKeysFor(record: ModelRecord): Promise<string[]> {
    const page = await pageFor(record)
    const source = page ? sources[page.source] : undefined
    return samplingKeys({ source: record.source, baseModel: record.baseModel, pageBaseModels: page && source?.pageBaseModels ? source.pageBaseModels(page) : [] })
  }

  /** The effective sizes and sampling of a merge's base parent (else its first model parent) found in the library; nothing when it is not there. */
  async function inheritedFrom(parents: { record?: string; sha256?: string; role?: string }[]): Promise<NonNullable<RegisterRequest['inherited']>> {
    for (const role of ['base', 'model']) {
      const parent = parents.find((item) => item?.role === role)
      if (!parent) continue
      const record = (parent.record ? await library.get(parent.record) : null) ?? (parent.sha256 ? await library.findBySha256(parent.sha256) : null)
      if (!record) continue
      const sizes = await sizesForRecord(record).catch(() => null)
      const sampling = await samplingForRecord(record).catch(() => null)
      const { from: _from, basis: _basis, sources: _sources, ...recipe } = sampling ?? ({} as Partial<ModelSampling>)
      return {
        ...(sizes ? { sizes: { native: sizes.native, sizes: sizes.sizes } } : {}),
        ...(sampling ? { sampling: recipe as NonNullable<RegisterRequest['inherited']>['sampling'] } : {}),
      }
    }
    return {}
  }

  function exampleImages(record: ModelRecord) {
    return record.media.filter((item) => item.kind === 'image' && item.meta).map((item) => ({ url: item.sourceUrl ?? mediaUrl(item.path), meta: item.meta }))
  }

  async function samplingForRecord(record: ModelRecord): Promise<ModelSampling | null> {
    const examples = examplesRecipe(exampleImages(record))
    return samplingFor({
      override: record.overrides.sampling ?? null,
      examples,
      profile: record.profile ?? null,
      baseModels: await lookupKeysFor(record),
      ownKeys: ownSamplingKeys(record.source),
      family: record.overrides.family ?? record.classification.family,
      names: [record.name, ...record.files.map((file) => file.name)],
    })
  }

  /** Without the assistant the state reads `off` whatever an earlier run left on the record. */
  function learningOf(record: ModelRecord): LearningState | null {
    if (!deps.assistant()) return { state: 'off', attempts: record.learning?.attempts ?? 0, at: record.learning?.at ?? record.updatedAt }
    return record.learning ?? null
  }

  async function sizesForRecord(record: ModelRecord): Promise<ModelSizes | null> {
    const family = record.overrides.family ?? record.classification.family
    const page = await pageFor(record)
    const source = page ? sources[page.source] : undefined
    const pageTexts = page && source?.pageTexts ? source.pageTexts(page) : []
    let stated: { sizes: SizePair[]; quote: string; label: string; url?: string } | null = null
    for (const text of pageTexts) {
      const found = statedSizes(text.text)
      if (found) {
        stated = { ...found, label: text.label, url: text.url }
        break
      }
    }
    return sizesFor({
      override: record.overrides.sizes ?? null,
      stated,
      // a profile written before sizes were checked may hold a bare list or a grid: only a real native pair counts
      assistant: Array.isArray(record.profile?.sizes?.value?.native) ? { ...record.profile.sizes.value, evidence: record.profile.sizes.evidence } : null,
      claims: record.classification.claims,
      baseModels: await lookupKeysFor(record),
      family,
    })
  }

  async function modelView(record: ModelRecord): Promise<ModelView> {
    const kind = record.overrides.kind ?? record.classification.kind
    const family = record.overrides.family ?? record.classification.family
    return {
      record,
      fits: fitsFor({ kind, family, format: record.classification.format, precision: record.classification.precision?.dominant ?? null }),
      paths: record.files.map((file) => library.resolvePath(file.path)),
      media: record.media.map((item) => ({
        url: mediaUrl(item.path), role: item.role, kind: item.kind, width: item.width, height: item.height, nsfwLevel: item.nsfwLevel, meta: item.meta,
      })),
      ...(record.card ? { cardUrl: `api/models/${record.id}/card` } : {}),
      sizes: await sizesForRecord(record),
      sampling: await samplingForRecord(record),
      ...(kind === 'lora' ? { strength: loraStrengthFor({ profile: record.profile ?? null, images: exampleImages(record), names: record.files.map((file) => file.path.split('/').pop() ?? ''), modelId: record.source?.type === 'civitai' ? record.source.modelId : null }) } : {}),
      negativePrompt: negativePromptFor({ profile: record.profile ?? null, images: exampleImages(record) }),
      profile: record.profile ?? null,
      learning: learningOf(record),
      nsfw: nsfwVerdict(nsfwInput(record)),
    }
  }

  return app
}

function mediaUrl(path: string) {
  // records store media as 'media/<id>/<file>'; URLs are relative so they work behind a proxy prefix
  const [, id, file] = path.split('/')
  return `api/media/${id}/${file}`
}

/** What a download job is asked to do (its params minus the record id it installs into). */
function downloadParams(request: Omit<DownloadRequest, 'title'>) {
  return {
    ref: request.ref.trim(),
    files: request.files,
    exclude: request.exclude,
    allowUnsafe: Boolean(request.allowUnsafe),
    link: request.link,
    asFolder: Boolean(request.asFolder),
    expectedSha256: request.sha256,
  }
}

function sameDownload(job: Job, params: ReturnType<typeof downloadParams>): boolean {
  const p = job.params as Partial<ReturnType<typeof downloadParams>>
  const key = (value: Partial<ReturnType<typeof downloadParams>>) =>
    JSON.stringify([value.ref, value.files ?? null, value.exclude ?? null, Boolean(value.allowUnsafe), value.link ? [value.link.view, value.link.folder, value.link.name] : null, Boolean(value.asFolder), value.expectedSha256 ?? null])
  return key(p) === key(params)
}

/** Does one of this target's accept rules take something a configured rule takes (a kind of it in a family of it)? */
function targetInScope(target: Target, s: Scope): boolean {
  if (!s.scoped) return true
  return target.accepts.some((rule) => {
    const family = 'is' in rule.family ? rule.family.is : rule.family.within
    return [rule.kind].flat().some((kind) => s.allowsItem({ kind, family }))
  })
}

/**
 * Narrows a source-specific search query (already in Civitai's or the Hub's own vocabulary) by
 * weightroom's own `family=`/`kind=` terms and the configured scope: Civitai gets the matching
 * `types`/`baseModels` intersected with whatever the request already asked for; the Hub gets the
 * family's tag only for a single requested family (the Hub ANDs its tag filters, so several
 * families' tags would match nothing). The configured scope and kinds on the Hub are applied
 * after the search, on the classified hits.
 */
function narrowSearchQuery(query: SearchQuery, terms: { families: string[]; kinds: Kind[] }, scope: Scope): SearchQuery {
  const intersect = (requested: string[] | undefined, wanted: string[] | null): string[] | undefined => {
    if (wanted == null) return requested?.length ? requested : undefined
    if (!requested?.length) return wanted
    const allowed = new Set(wanted)
    return requested.filter((value) => allowed.has(value))
  }
  if (query.source === 'civitai') {
    const q = query as CivitaiSearchQuery
    const fromTerms = terms.kinds.length ? [...new Set(terms.kinds.flatMap((kind) => civitaiTypesToFind(kind)))] : null
    const fromScope = scope.civitaiTypes()
    const types = intersect(q.types, fromTerms == null ? fromScope : fromScope == null ? fromTerms : fromTerms.filter((t) => fromScope.includes(t)))
    const baseFromTerms = terms.families.length ? [...new Set(terms.families.flatMap((f) => civitaiBaseModelsForFamily(f, { lineage: true })))] : null
    const baseFromScope = scope.civitaiBaseModels()
    const baseModels = intersect(
      q.baseModels,
      baseFromTerms == null ? baseFromScope : baseFromScope == null ? baseFromTerms : baseFromTerms.filter((b) => baseFromScope.includes(b)),
    )
    const nsfw = scope.nsfwAllowed ? q.nsfw : false
    return {
      ...q, ...(types ? { types } : {}), ...(baseModels ? { baseModels } : {}), ...(nsfw === undefined ? {} : { nsfw }),
      ...(scope.nsfwAllowed ? {} : { rating: undefined, safeRating: scope.configuration.nsfw?.safeRating, hiddenWords: scope.configuration.nsfw?.hiddenWords }),
    }
  }
  const q = query as HfSearchQuery | ModelScopeSearchQuery
  const tagsFromTerms = terms.families.length === 1 ? getFamily(terms.families[0]!)?.aliases.hfTags?.slice(0, 1) ?? [] : []
  const tags = [...new Set([...(q.tags ?? []), ...tagsFromTerms])]
  const nsfw = scope.nsfwAllowed ? q.nsfw : false
  return { ...q, ...(tags.length ? { tags } : {}), ...(nsfw === undefined ? {} : { nsfw }), ...(scope.nsfwAllowed ? {} : { rating: undefined }) }
}

/** Narrows a source's own vocabulary to what the scope allows (`/api/sources/:source/vocabulary`). */
function scopeVocabulary(vocabulary: SourceVocabulary, scope: Scope): SourceVocabulary {
  if (vocabulary.source === 'civitai') {
    const types = scope.civitaiTypes()
    const baseModels = scope.civitaiBaseModels()
    return { ...vocabulary, types: types ? vocabulary.types.filter((t) => types.includes(t)) : vocabulary.types, baseModels: baseModels ? vocabulary.baseModels.filter((b) => baseModels.includes(b)) : vocabulary.baseModels }
  }
  return vocabulary
}

function libraryQuery(c: Context): LibraryQuery {
  const q = (name: string) => c.req.query(name) || undefined
  return {
    q: q('q'), kind: q('kind') as Kind | undefined, family: q('family'), lineage: c.req.query('lineage') !== 'false', compatible: c.req.query('compatible') !== 'false',
    source: q('source') as LibraryQuery['source'], tag: q('tag'), target: q('target'), view: q('view') as LibraryQuery['view'],
    sort: q('sort') as LibraryQuery['sort'], limit: numberOr(c.req.query('limit'), 60), offset: numberOr(c.req.query('offset'), 0),
  }
}

function nsfwInput(record: ModelRecord) {
  return { nsfw: record.nsfw, overrides: record.overrides, name: record.name, version: record.version, tags: record.tags }
}

function pickPatch(patch: RecordPatch): RecordPatch {
  const result: RecordPatch = {}
  if (patch.overrides) {
    const sampling = (patch.overrides as Record<string, unknown>).sampling
    if (sampling != null && (typeof sampling !== 'object' || Array.isArray(sampling))) throw new BadRequest('overrides.sampling must be a recipe object or null.')
    const nsfw = (patch.overrides as Record<string, unknown>).nsfw
    if (nsfw != null && typeof nsfw !== 'boolean') throw new BadRequest('overrides.nsfw must be true, false or null.')
    result.overrides = patch.overrides
  }
  if (Array.isArray(patch.tags)) result.tags = patch.tags.map(String)
  if (Array.isArray(patch.triggerWords)) result.triggerWords = patch.triggerWords.map(String)
  if (typeof patch.notes === 'string') result.notes = patch.notes
  if (typeof patch.name === 'string' && patch.name.trim()) result.name = patch.name.trim()
  return result
}

function numberOr(value: string | undefined, fallback: number) {
  const parsed = Number(value)
  return Number.isFinite(parsed) && parsed >= 0 ? Math.floor(parsed) : fallback
}

const TYPES: Record<string, string> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', gif: 'image/gif', avif: 'image/avif',
  mp4: 'video/mp4', webm: 'video/webm', svg: 'image/svg+xml', js: 'text/javascript', css: 'text/css', html: 'text/html; charset=utf-8',
  json: 'application/json', ico: 'image/x-icon', woff2: 'font/woff2', txt: 'text/plain; charset=utf-8',
}

function contentTypeOf(name: string) {
  return TYPES[name.split('.').pop()?.toLowerCase() ?? ''] ?? 'application/octet-stream'
}

/** The selected file that carries the weights: the largest selected safetensors/gguf. */
function mainFile(resolution: Resolution): RemoteFile | undefined {
  return resolution.files
    .filter((file) => resolution.selected.includes(file.path) && (file.format === 'safetensors' || file.format === 'gguf'))
    .sort((a, b) => (b.size ?? 0) - (a.size ?? 0))[0]
}

const PREFLIGHT_MS = 20_000

/**
 * Read the main file's header (two small range requests) and classify it together with the
 * source's own evidence and its file name — so a preview can say "SDXL VAE · fp32 · fits SDXL
 * Illustrious" before anything is downloaded. Best effort: any failure just means no preview.
 */
async function preflight(source: Source, resolution: Resolution, signal: AbortSignal): Promise<Classification | null> {
  const main = mainFile(resolution)
  if (!main) return null
  const timeout = AbortSignal.timeout(PREFLIGHT_MS)
  const combined = AbortSignal.any([signal, timeout])
  try {
    const inspection = await inspect(byteSourceReader(source.bytes(main)), combined)
    const sourceClaims: Claim[] = [
      ...(resolution.kind ? [{ attr: 'kind' as const, value: resolution.kind, from: 'source.kind', weight: 0.7 }] : []),
      ...(resolution.family ? [{ attr: 'family' as const, value: resolution.family, from: 'source.family', weight: 0.7 }] : []),
    ]
    return classify([...resolution.claims, ...sourceClaims, ...claimsFromPath(main.name), ...inspection.claims], { precision: inspection.precision, format: inspection.format })
  } catch {
    return null
  }
}
