import * as v from 'valibot'
import type { SubagentDeclaration } from '../../../../../infrastructure/conductor/contracts/agents'
import type { WeightroomClient as NativeWeightroomClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import { NOTE_LIMITS, RESEARCH_VERDICTS } from '../../../../../infrastructure/weightroom/packages/core/src/research'
import type { SamplingRecipe } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { Family, Kind, ModelResearch, NotesSummary, ResearchNote, SearchHit } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { engineRegistry, type ImageEngine, type VideoEngine } from '~/lib/engines'
import { sortLoras } from '~/lib/image-inference/catalog'
import type { ActiveImageInference } from '~/lib/image-inference/config'
import { engineSummary } from '~/lib/image-inference/instructions'
import { lineModels, lineOfModel, lineTitle, type EngineLine } from '~/lib/image-inference/lines'
import { enginePrompting } from '~/lib/image-inference/prompting'
import { defineTool, excerpt, type AgentTool, type JsonValue, once } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import {
  downloadFromStore, downloadProgress, installedKey, installedKeys, parseStoreRef, readStorePage, searchStore, storePage, storeRef,
} from '~/server/image-inference/model-store'
import { sourceNsfw } from '~/lib/models-policy/policy'
import {
  civitaiBaseModels, contentShows, nativeFamilies, SCOUT_CONTENT, scoutContent, scoutFamilies, scoutPlace, type ScoutContent, type ScoutGround, type ScoutPlace, type ScoutRole,
} from './rules'
import { matching, optionLine, plainTags } from './options'
import { ScoutRefusal } from './refusal'
import { checkpointNotes, isVideoEngine, searchHubForVideo } from './video'

/**
 * The model scout, shared by the agents that work an engine line (the image agent, the forge agent): a subagent of the turn
 * (Conductor runs it on the turn's model, beside the agent) that researches models and LoRAs for the session's engine line,
 * all through Weightroom's API: store searches and the local catalog of every model seen before (`search_store`, `catalog_search`), many pages at a glance (`survey_models`,
 * Weightroom's digests), whole pages (`read_store_page`), what is installed (`library_models`), research notes every
 * session, app and person shares (`research_notes`, `note_model`), and downloads (`download_model`). Weightroom answers
 * searches and pages from its source cache while they are fresh and queues every call to Civitai and the Hub at its
 * request gate, so the scout keeps nothing of its own: what it concludes goes into Weightroom's notes. What it finds must
 * run on the session's line (a model of the line, a LoRA its engine loads), within the content its task asks for and the
 * workspace's NSFW setting (domain/scout.ts). Its words are agent doc `toolsets/model-scout`; every step shows in the
 * turn's log under its name, linked to the page in the Model Library where there is one. `createModelScout` takes what
 * differs between hosts: the toolset whose catalog entry offers it, the session's engine line, the engine the turn runs on.
 * A host may run a video engine (MiniMax H3 in Video › Scratch): the engine is its one line (`videoScoutLine`), the search
 * covers its families and Civitai base model for its checkpoints, LoRAs, control patch and embeddings (`roles: VIDEO_ROLES`),
 * and a download notes what a page says of the checkpoint it was made for (video.ts). A host that also makes songs names its
 * music engine (`music`: MiniMax Music 3): its checkpoints are the `music` role, searched, checked and installed for that engine.
 */

const DEFAULT_DOC = 'toolsets/model-scout'
export const SCOUT = 'scout'
/** Who the scout's notes are by in Weightroom, where every session, app and person reads them. */
export const SCOUT_AUTHOR = 'AIStudio model scout'

export { ScoutRefusal }

/**
 * The engine line a scout researches for: its engine, the line (null: any line of the engine), every line, and the line's title.
 * A video engine has no lines: it is its own line (`videoScoutLine`, video.ts: line null, no lines, its label as the title).
 */
export type ScoutLine = { engine: ImageEngine | VideoEngine; line: EngineLine | null; lines: EngineLine[]; title: string }

/** What the agent generates with this turn, as the scout words it: the summary line, the model's name and the prompting preset's id (image engines only). */
export type ScoutActive = { summary: string; model: string | null; preset: string | null }

/** What a host (a plugin's toolset) gives the scout. */
export type ScoutHost = {
  /** The toolset whose catalog entry offers the scout's tools (`useConfiguredTool` semantics). */
  toolset: string
  /** The catalog tool that offers all of the scout's tools; each tool's own name when unset. */
  listed?: string
  /** The session's engine line. Throws a `ScoutRefusal` when it cannot be known. */
  line(context: ToolsetContext): Promise<ScoutLine>
  /** The engine the agent generates with this turn: an image engine's active setup, or for a video engine its summary (`ScoutActive`). */
  active(context: ToolsetContext): ActiveImageInference | ScoutActive
  /** The agent docs file whose sections word the scout (`## Instructions`, `## Tool: <name>`, Waiting…); the image scout's `toolsets/model-scout` when unset. */
  doc?: string
  /** What the `role` input takes: models and LoRAs when unset; a video host adds 'control' (the control patch) and 'embedding', and 'music' with `music`. */
  roles?: readonly ScoutRole[]
  /** The engine whose checkpoints the `music` role is (an audio engine's model role: MiniMax Music 3 in Video › Scratch); none when unset. */
  music?: string
  /** The turn's setup resolved again after the library changed under it (a download); optional. */
  refresh?(context: ToolsetContext): Promise<unknown>
  /** The tools that take an installed name, as the scout's download result says it ("add_base_lora"). */
  use?: string
  /** Told what a download (or a model already there) installed, by kind and name, and the role it was downloaded as, once it is in the catalog; a host may start work on it (a checkpoint's converted copy). A failure is ignored: it never holds back the answer. */
  afterDownload?(context: ToolsetContext, installed: { kind: string; name: string }[], role: ScoutRole | null): Promise<void> | void
}

const roleWords = (role?: ScoutRole) => role === 'model' ? 'models' : role === 'lora' ? 'LoRAs' : role === 'control' ? 'control patches' : role === 'embedding' ? 'embeddings' : role === 'music' ? 'song models' : 'models and LoRAs'

/** What an engine's roles take, for a refusal: a model or LoRA; a video engine may also take control patches and embeddings, and its host song models. */
function takesWords(ground: Pick<ScoutGround, 'roles'>) {
  const words = ['a model', 'LoRA', ...(ground.roles.control ? ['control patch'] : []), ...(ground.roles.embedding ? ['embedding'] : []), ...(ground.roles.music ? ['song model'] : [])]
  return `${words.slice(0, -1).join(', ')} or ${words.at(-1)}`
}

const isActive = (active: ActiveImageInference | ScoutActive): active is ScoutActive => 'summary' in active
/** The active setup as the scout words it, whichever kind of engine the host runs. */
const activeOf = (active: ActiveImageInference | ScoutActive): ScoutActive => isActive(active) ? active : { summary: engineSummary(active), model: active.model.name, preset: active.preset.id }

/** How a model is received: downloads, rating (with how many rated) and likes, the ones the source has. */
const reception = (stats: { downloads?: number | null; rating?: number | null; ratingCount?: number | null; likes?: number | null } | null | undefined): Record<string, JsonValue> => ({
  ...(stats?.downloads ? { downloads: stats.downloads } : {}),
  ...(stats?.rating ? { rating: Math.round(stats.rating * 10) / 10, ...(stats.ratingCount ? { rated: stats.ratingCount } : {}) } : {}),
  ...(stats?.likes ? { likes: stats.likes } : {}),
})

/** "2 recommended, 1 rejected": what the research notes say of a model, in short. */
const notesWords = (summary: NotesSummary) => (['recommended', 'promising', 'rejected'] as const).filter((verdict) => summary[verdict]).map((verdict) => `${summary[verdict]} ${verdict}`).join(', ')

/** "steps 28 · cfg 5 · euler_ancestral · karras": the settings a model's examples agree on. */
function recipeWords(recipe: SamplingRecipe | null): string | null {
  if (!recipe) return null
  const schedule = recipe.schedule?.kind === 'scheduler' ? recipe.schedule.scheduler : recipe.schedule ? 'flow schedule' : ''
  const parts = [recipe.steps ? `steps ${recipe.steps}` : '', recipe.cfg !== null ? `cfg ${recipe.cfg}` : '', recipe.sampler ?? '', schedule].filter(Boolean)
  return parts.length ? parts.join(' · ') : null
}

/** One research note as the scout reads it, its reasons cut to `chars`. */
const noteLine = (note: ResearchNote, chars: number): Record<string, JsonValue> => ({
  verdict: note.verdict, topic: note.topic, why: excerpt(note.text, chars),
  ...(note.prompting ? { prompting: excerpt(note.prompting, chars) } : {}), ...(note.strength !== null ? { strength: note.strength } : {}),
  ...(note.versionId ? { version: note.versionId } : {}), by: note.author, at: note.updatedAt.slice(0, 10),
})

export function createModelScout(host: ScoutHost) {
  const DOC = host.doc ?? DEFAULT_DOC
  /** The scout exists when the catalog offers its tools and the model store can be reached. */
  const scouting = (context: ToolsetContext) => Boolean(context.services.modelStore) && context.catalog.toolsets.find((entry) => entry.id === host.toolset)?.tools[host.listed ?? 'search_store'] === true

  /** Offers one of the scout's tools to the scout (the catalog entry of the host's toolset decides, as `useConfiguredTool` does). */
  function declare(context: ToolsetContext, tool: AgentTool) {
    const toolset = context.catalog.toolsets.find((entry) => entry.id === host.toolset)
    if (toolset?.tools[host.listed ?? tool.name] !== true) return
    if (context.tools.has(tool.name)) throw new Error(`Two toolsets declare the tool ${tool.name}.`)
    context.tools.set(tool.name, tool)
  }

  function register(context: ToolsetContext) {
    if (!scouting(context)) return
    const scout = context.policies.images.scout
    const registry = engineRegistry(context.catalog)
    const plain = plainTags(registry)
    const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {})
    // a scout's calls may wait their turn behind Weightroom's request gate (a survey reads many pages)
    const store = () => context.services.modelStore!({ timeoutMs: scout.researchMs })
    let families: Promise<Family[]> | null = null

    /** The host's music engine (its checkpoints are the `music` role), when it names one the catalog has. */
    const musicEngine = host.music && (host.roles ?? []).includes('music') ? registry.get(host.music) ?? null : null

    /** The session's line with Weightroom's families: what the scout's rules read (domain/scout.ts). */
    async function groundOf(client: NativeWeightroomClient): Promise<ScoutLine & { ground: ScoutGround }> {
      const session = await host.line(context)
      const model = registry.role(session.engine.id, 'model')
      const lora = registry.role(session.engine.id, 'lora')
      if (!model || !lora) throw new ScoutRefusal(`${session.engine.label} takes no models or LoRAs from the model store.`)
      // a video engine may also take a control patch and style embeddings (the registry derives their roles from its declaration)
      const control = isVideoEngine(session.engine) ? registry.role(session.engine.id, 'control') : null
      const embedding = isVideoEngine(session.engine) ? registry.role(session.engine.id, 'embedding') : null
      const music = musicEngine ? registry.role(musicEngine.id, 'model') : null
      families ??= client.taxonomy({ all: true }, context.signal).then((taxonomy) => taxonomy.families)
      const known = await families.catch((error) => { families = null; throw error })
      return {
        ...session,
        ground: {
          engine: session.engine.id, roles: { model, lora, ...(control ? { control } : {}), ...(embedding ? { embedding } : {}), ...(music ? { music } : {}) }, prompting: context.docs.prompting,
          lines: session.lines, line: session.line, families: known, ...(isVideoEngine(session.engine) ? { aliased: true } : {}),
        },
      }
    }

    /** The content asked for within the workspace's NSFW setting; adult content the workspace hides is refused. */
    async function contentOf(asked: ScoutContent): Promise<ScoutContent> {
      const content = scoutContent(asked, await context.services.allowNsfw?.() ?? false)
      if (!content) throw new ScoutRefusal('This workspace\'s NSFW setting hides adult content: only SFW models can be searched, surveyed, read or downloaded here.')
      return content
    }

    /** The exact families and kinds a search covers for the role asked (models and LoRAs when none is). */
    function coverage(ground: ScoutGround, title: string, role: ScoutRole | undefined, wide: boolean) {
      if (role && !ground.roles[role]) throw new ScoutRefusal(`${title} takes no ${roleWords(role)}.`)
      const roles: ScoutRole[] = role ? [role] : ['model', 'lora']
      const found = [...new Set(roles.flatMap((item) => scoutFamilies(ground, item, wide)))]
      if (!found.length) throw new ScoutRefusal(`The model library knows no model family for ${roleWords(role)} of ${title} yet.`)
      return { families: found, kinds: [...new Set(roles.flatMap((item) => ground.roles[item]!.kinds))] as Kind[] }
    }

    const refOf = (text: string) => {
      const parsed = parseStoreRef(text)
      if (!parsed) throw new ScoutRefusal(`"${text}" is not a model ref: write source:id as results give it (civitai:257749, hf:org/repo).`)
      return parsed
    }

    /** A found model as the scout reads it: its ref and name, where it belongs, how it is received, whether it is adult or installed, and its notes. */
    function hitOf(hit: SearchHit, place: ScoutPlace, installed: Set<string>, extra: Record<string, JsonValue> = {}): Record<string, JsonValue> {
      const tags = hit.tags.filter((tag) => !plain.has(tag.toLowerCase())).slice(0, 6)
      return {
        ref: storeRef(hit.source, hit.id), name: hit.name, role: place.role, ...(place.line ? { line: place.line } : {}), ...(place.fit ? { fit: place.fit } : {}),
        ...(hit.baseModel ? { base: hit.baseModel } : {}), ...(hit.creator ? { by: hit.creator.name } : {}), ...reception(hit.stats),
        ...(hit.updatedAt ? { updated: hit.updatedAt.slice(0, 10) } : {}), ...(tags.length ? { tags } : {}),
        nsfw: sourceNsfw(hit), installed: installed.has(installedKey(hit.source, hit.id)), ...(hit.notes ? { notes: notesWords(hit.notes) } : {}),
        ...(hit.missing?.length ? { missing_words: hit.missing } : {}), ...extra, page: storePage(hit.source, hit.id),
      }
    }

    /** A surveyed page at a glance: reception, versions, its description, what its examples show and how they were made, and its notes. */
    function surveyItem(research: ModelResearch, place: ScoutPlace, installed: Set<string>): Record<string, JsonValue> {
      const digest = research.digest
      const newest = digest.newest
      const themes = digest.examples.themes.map((theme) => `${theme.term} ×${theme.count}`).join(', ')
      const loras = digest.examples.loras.slice(0, 6).map((lora) => `${lora.name} ×${lora.count}`).join(', ')
      const settings = recipeWords(digest.examples.recipe)
      return {
        ref: storeRef(digest.source, digest.id), name: digest.name, role: place.role, ...(place.line ? { line: place.line } : {}), ...(place.fit ? { fit: place.fit } : {}),
        nsfw: sourceNsfw(digest), installed: installed.has(installedKey(digest.source, digest.id)), ...(digest.creator ? { by: digest.creator } : {}), ...reception(digest),
        ...(digest.baseModels.length ? { base: digest.baseModels.join(', ') } : {}), versions: digest.versions,
        ...(newest ? { newest: {
          version: newest.id, name: newest.name, ...(newest.publishedAt ? { published: newest.publishedAt.slice(0, 10) } : {}),
          ...(newest.triggerWords.length ? { triggers: newest.triggerWords.join(', ') } : {}), ...(newest.earlyAccess ? { early_access: true } : {}),
          ...(newest.sizeBytes ? { size_gb: Math.round(newest.sizeBytes / 1e8) / 10 } : {}),
        } } : {}),
        ...(digest.description ? { about: digest.description } : {}),
        examples: `${digest.examples.images} images, ${digest.examples.prompts} prompts, ${digest.examples.adult} adult`,
        ...(themes ? { themes } : {}), ...(settings ? { settings } : {}), ...(loras ? { loras_used: loras } : {}),
        ...(research.notes.length ? { notes: research.notes.map((note) => noteLine(note, scout.aboutChars)) } : {}),
        page: storePage(digest.source, digest.id),
      }
    }

    type Done = { output: JsonValue; label: string; detail?: string | null; link?: string | null }
    /** One step of the scout's log (and its /scout window): running, then done with what it found, or failed with why, which the scout reads too. */
    async function step(start: { kind: string; label: string; link?: string | null }, work: () => Promise<Done>): Promise<{ output: JsonValue }> {
      const id = context.record({ kind: start.kind, label: start.label, status: 'running', detail: null, imageId: null, agent: SCOUT, link: start.link ?? null })
      try {
        const done = await work()
        context.update(id, { status: 'done', label: done.label, detail: done.detail ?? null, ...(done.link !== undefined ? { link: done.link } : {}) })
        return { output: done.output }
      } catch (error) {
        context.signal.throwIfAborted()
        const message = error instanceof Error ? error.message : String(error)
        context.update(id, { status: 'failed', detail: message })
        return { output: { ok: false, error: message } }
      }
    }

    const words = v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.queryChars)), '')
    const ref = v.pipe(v.string(), v.trim(), v.minLength(3), v.maxLength(context.policies.validation.pathChars))
    const version = v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(context.policies.validation.pathChars)))
    const role = v.optional(v.picklist(host.roles ?? ['model', 'lora']))
    const content = v.optional(v.picklist(SCOUT_CONTENT), 'any')
    const wide = v.optional(v.boolean(), false)
    const names = (items: Record<string, JsonValue>[]) => items.slice(0, 4).map((item) => String(item.name ?? item.model ?? '')).filter(Boolean).join(' · ') || null

    declare(context, defineTool({
      name: 'search_store', agent: SCOUT,
      description: describe('search_store'),
      input: v.strictObject({
        query: words, role, wide, content,
        source: v.optional(v.picklist(['civitai', 'hf']), 'civitai'),
        sort: v.optional(v.picklist(['Highest Rated', 'Most Downloaded', 'Most Liked', 'Most Collected', 'Newest'])),
        period: v.optional(v.picklist(['Week', 'Month', 'Year', 'AllTime'])),
        cursor: v.optional(v.pipe(v.string(), v.maxLength(context.policies.validation.pathChars))),
      }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => {
        const where = `${data.source === 'hf' ? 'the Hugging Face Hub' : 'Civitai'}${data.query ? ` for "${data.query}"` : ''}`
        return step({ kind: 'search', label: `Searching ${where}` }, async () => {
          const client = await store()
          const { ground, title, engine } = await groundOf(client)
          const shown = await contentOf(data.content)
          const { families: wanted, kinds } = coverage(ground, title, data.role, data.wide)
          // on the Hub several families mean no family filter at all, so it is searched for the engine's own (wide: all of them)
          const covered = data.source === 'hf' && !data.wide ? nativeFamilies(ground, wanted, data.role) : wanted
          // the Model Library's Browse route for the same search
          const params = new URLSearchParams()
          for (const family of covered) params.append('family', family)
          for (const kind of kinds) params.append('kind', kind)
          if (data.query) params.set('q', data.query)
          if (data.sort) params.set('sort', data.sort)
          const search = {
            source: data.source, query: data.query, families: covered, baseModels: data.source === 'civitai' ? civitaiBaseModels(ground, covered) : [], kinds,
            sort: data.sort, period: data.period, limit: scout.searchLimit, nsfw: shown !== 'sfw', cursor: data.cursor,
          }
          const [page, installed] = await Promise.all([
            // a video engine's repos on the Hub are not text-to-image models
            data.source === 'hf' && isVideoEngine(engine) ? searchHubForVideo(client, search, context.signal) : searchStore(client, search, context.signal),
            installedKeys(client, context.signal),
          ])
          const placed = page.hits.map((hit) => ({ hit, place: scoutPlace(ground, hit) }))
          const kept = placed.filter(({ hit, place }) => place.usable && (!data.role || place.role === data.role) && contentShows(shown, sourceNsfw(hit)))
          const hits = kept.map(({ hit, place }) => hitOf(hit, place, installed))
          return {
            output: {
              line: title, looked_for: roleWords(data.role), content: shown, ...(data.sort ? { sort: data.sort } : {}), hits, next: page.next,
              ...(page.restarted ? { restarted: 'That cursor was the next page of another search, so these are the first results of this one; pass a search\'s own next to read on.' } : {}),
              ...(placed.length > kept.length ? { left_out: `${placed.length - kept.length} of another line or kind, or outside the content asked for` } : {}),
            },
            label: `Searched ${where} (${roleWords(data.role)} for ${title}): ${hits.length} found`, detail: names(hits),
            link: `${data.source}?${params.toString().replaceAll('%2F', '/')}`,
          }
        })
      }),
    }))

    declare(context, defineTool({
      name: 'catalog_search', agent: SCOUT,
      description: describe('catalog_search'),
      input: v.strictObject({
        query: words, role, wide, content,
        sort: v.optional(v.picklist(['match', 'downloads', 'rating', 'likes', 'updated', 'seen'])),
        seen_within_hours: v.optional(v.pipe(v.number(), v.minValue(1))),
        offset: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0)), 0),
      }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => step({ kind: 'catalog', label: `Looking through the models seen before${data.query ? ` for "${data.query}"` : ''}` }, async () => {
        const client = await store()
        const { ground, title } = await groundOf(client)
        const shown = await contentOf(data.content)
        const { families: covered, kinds } = coverage(ground, title, data.role, data.wide)
        const [page, installed] = await Promise.all([
          client.catalog({
            ...(data.query ? { q: data.query } : {}), family: covered, lineage: false, kind: kinds, content: shown, ...(data.sort ? { sort: data.sort } : {}),
            ...(data.seen_within_hours ? { seenWithinHours: data.seen_within_hours } : {}), limit: scout.catalogLimit, offset: data.offset,
          }, context.signal),
          installedKeys(client, context.signal),
        ])
        // Weightroom's catalog filters by the sources' flags alone: the explicit terms are checked here
        const hits = page.items.filter((item) => contentShows(shown, sourceNsfw(item.hit))).map((item) => ({ item, place: scoutPlace(ground, item.hit) }))
          .filter(({ place }) => place.usable && (!data.role || place.role === data.role))
          .map(({ item, place }) => hitOf(item.hit, place, installed, { ...(item.description ? { about: excerpt(item.description, scout.aboutChars) } : {}), page_read: item.detailAt !== null }))
        return {
          output: { line: title, looked_for: roleWords(data.role), content: shown, total: page.total, hits, next: page.next },
          label: `Looked through ${page.total} ${roleWords(data.role)} of ${title} seen before${data.query ? ` for "${data.query}"` : ''}`, detail: names(hits),
        }
      })),
    }))

    declare(context, defineTool({
      name: 'survey_models', agent: SCOUT,
      description: describe('survey_models'),
      input: v.strictObject({ refs: v.pipe(v.string(), v.minLength(3), v.maxLength(context.policies.validation.pathChars * scout.surveyMax)), content }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => step({ kind: 'survey', label: 'Surveying model pages' }, async () => {
        const wanted = [...new Map(data.refs.split(/[\s,]+/).filter(Boolean).map((text) => refOf(text)).map((item) => [storeRef(item.source, item.id), item])).values()]
        if (!wanted.length) throw new ScoutRefusal('Name the models to survey: their refs, comma-separated.')
        if (wanted.length > scout.surveyMax) throw new ScoutRefusal(`At most ${scout.surveyMax} models per survey: survey the rest in another call.`)
        const client = await store()
        const { ground, engine, line, title } = await groundOf(client)
        const shown = await contentOf(data.content)
        // the line's own quality tags say how its prompts ask for quality, not what a model is for
        const presetId = line?.preset ?? activeOf(host.active(context)).preset
        const preset = isVideoEngine(engine) ? undefined : enginePrompting(context.docs.prompting, engine.id).presets.find((item) => item.id === presetId)
        const [results, installed] = await Promise.all([
          client.digests({ models: wanted, terms: scout.exampleTerms, descriptionChars: scout.descriptionChars, ...(preset?.qualityTags.length ? { exclude: preset.qualityTags } : {}) }, undefined, context.signal),
          installedKeys(client, context.signal),
        ])
        const models = results.items.map((item): Record<string, JsonValue> => {
          const at = storeRef(item.source, item.id)
          if ('error' in item) return { ref: at, error: item.error }
          const digest = item.research.digest
          // the newest version is what a download gets
          const place = scoutPlace(ground, { kind: digest.kind, family: digest.newest?.family ?? digest.family })
          if (!place.usable) return { ref: at, name: digest.name, left_out: place.role === 'model' ? `a model of ${place.line ?? 'another line'}, not of ${title}` : `not ${takesWords(ground)} ${engine.label} takes` }
          if (!contentShows(shown, sourceNsfw(digest))) return { ref: at, name: digest.name, left_out: `${sourceNsfw(digest) ? 'adult' : 'not adult'} content, outside the content asked for` }
          return surveyItem(item.research, place, installed)
        })
        const read = models.filter((item) => !('error' in item) && !('left_out' in item))
        return { output: { line: title, content: shown, models }, label: `Surveyed ${read.length} of ${wanted.length} model pages`, detail: names(read) }
      })),
    }))

    declare(context, defineTool({
      name: 'read_store_page', agent: SCOUT,
      description: describe('read_store_page'),
      input: v.strictObject({ ref, version }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => {
        const parsed = parseStoreRef(data.ref)
        return step({ kind: 'store-page', label: `Reading ${data.ref}`, link: parsed ? storePage(parsed.source, parsed.id) : null }, async () => {
          const { source, id } = refOf(data.ref)
          const client = await store()
          const { ground, engine } = await groundOf(client)
          const page = await readStorePage(client, source, id, context.policies.models, { version: data.version, signal: context.signal })
          if (sourceNsfw({ ...page, version: page.versions.find((item) => item.id === page.version?.id)?.name }) && !(await context.services.allowNsfw?.())) throw new ScoutRefusal(`${page.name} is adult content and this workspace's NSFW setting hides it.`)
          const chosen = page.versions.find((item) => item.id === page.version?.id)
          const place = scoutPlace(ground, { kind: chosen?.kind ?? page.kind, family: chosen?.family ?? page.family })
          const notes = await client.notes({ source, model: id, limit: scout.notesLimit }, context.signal)
          const fits = page.version?.fits.filter((fit) => fit.level !== 'incompatible').map((fit) => registry.all.find((item) => item.target === fit.target)?.label ?? fit.target) ?? []
          const warnings = isVideoEngine(engine) ? checkpointNotes(place.role, `${page.name}\n${chosen?.name ?? ''}\n${page.tags.join(' ')}\n${page.text}`, Boolean(chosen?.family ?? page.family)) : []
          return {
            output: {
              ...page, ref: storeRef(source, id), role: place.role, ...(place.line ? { line: place.line } : {}), ...(place.fit ? { fit: place.fit } : {}),
              usable: place.usable, ...(warnings.length ? { warnings } : {}), ...(notes.items.length ? { notes: notes.items.map((note) => noteLine(note, scout.descriptionChars)) } : {}),
            } as unknown as JsonValue,
            label: `Read "${page.name}"`, detail: place.usable ? fits.length ? `fits ${fits.join(', ')}` : `fits none of the engines` : `not usable on ${engine.label} here`, link: page.page,
          }
        })
      }),
    }))

    declare(context, defineTool({
      name: 'library_models', agent: SCOUT,
      description: describe('library_models'),
      input: v.strictObject({ query: words }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => step({ kind: 'library', label: 'Listing what is installed' }, async () => {
        const { engine, line, lines, title } = await host.line(context)
        const [catalog, songs] = await Promise.all([context.services.imageCatalog?.(engine.id), musicEngine ? context.services.imageCatalog?.(musicEngine.id).catch(() => null) : null])
        if (!catalog) throw new ScoutRefusal('The model library could not be read.')
        const active = activeOf(host.active(context))
        const models = matching(line ? lineModels(context.docs.prompting, line, catalog) : catalog.models, data.query)
        // the LoRAs of the model's own family first
        const loras = matching(sortLoras(catalog.models.find((item) => item.name === active.model) ?? null, catalog.loras), data.query)
        const limit = context.policies.images.listModels
        const lineOf = (lineage: readonly string[]) => {
          const id = lineage.length ? lineOfModel(context.docs.prompting, engine.id, lineage) : null
          return id ? lineTitle(lines, id) : null
        }
        const triggers = (words: string[]): Record<string, JsonValue> => words.length ? { trigger_words: words } : {}
        return {
          output: {
            line: title, in_use: active.summary,
            models: models.slice(0, limit).map((option) => optionLine(option, plain, triggers(option.triggerWords))),
            ...(models.length > limit ? { more_models: models.length - limit } : {}),
            loras: loras.slice(0, limit).map((option) => optionLine(option, plain, { ...(lineOf(option.lineage) ? { line: lineOf(option.lineage) } : {}), ...triggers(option.triggerWords) })),
            ...(loras.length > limit ? { more_loras: loras.length - limit } : {}),
            ...(songs ? { song_models: matching(songs.models, data.query).slice(0, limit).map((option) => optionLine(option, plain, {})) } : {}),
            ...(catalog.error ? { problem: catalog.error } : {}),
          },
          label: `Listed what ${title} has installed${data.query ? ` for "${data.query}"` : ''}: ${models.length} models, ${loras.length} LoRAs`,
        }
      })),
    }))

    declare(context, defineTool({
      name: 'research_notes', agent: SCOUT,
      description: describe('research_notes'),
      input: v.strictObject({ query: words, role, wide, content, verdict: v.optional(v.picklist(RESEARCH_VERDICTS)), ref: v.optional(ref) }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => step({ kind: 'notes', label: `Reading research notes${data.query ? ` on "${data.query}"` : data.ref ? ` on ${data.ref}` : ''}` }, async () => {
        const client = await store()
        const { ground, title } = await groundOf(client)
        const shown = await contentOf(data.content)
        const one = data.ref ? refOf(data.ref) : null
        const about = one ? { source: one.source, model: one.id } : (() => {
          const { families: covered, kinds } = coverage(ground, title, data.role, data.wide)
          return { family: covered, lineage: false, kind: kinds }
        })()
        const page = await client.notes({ ...(data.query ? { q: data.query } : {}), ...about, ...(data.verdict ? { verdict: [data.verdict] } : {}), limit: scout.notesLimit }, context.signal)
        const notes = page.items.filter((note) => contentShows(shown, note.model ? sourceNsfw(note.model.hit) : sourceNsfw({ nsfw: note.nsfw, name: note.modelName }))).map((note) => {
          const place = scoutPlace(ground, { kind: note.kind, family: note.family })
          // one model's notes whole; a search's cut, the model's own notes are a ref away
          return { ref: storeRef(note.source, note.modelId), model: note.modelName, role: place.role, ...(place.line ? { line: place.line } : {}), usable: place.usable, ...noteLine(note, one ? NOTE_LIMITS.text : scout.descriptionChars) }
        })
        return { output: { line: title, total: page.total, notes }, label: `Read ${notes.length} research notes${data.query ? ` on "${data.query}"` : ''}`, detail: names(notes) }
      })),
    }))

    declare(context, defineTool({
      name: 'note_model', agent: SCOUT,
      description: describe('note_model'),
      input: v.strictObject({
        ref, version,
        verdict: v.picklist(RESEARCH_VERDICTS),
        topic: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(NOTE_LIMITS.topic)),
        why: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(NOTE_LIMITS.text)),
        prompting: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(NOTE_LIMITS.prompting))),
        strength: v.optional(v.pipe(v.number(), v.minValue(-NOTE_LIMITS.strength), v.maxValue(NOTE_LIMITS.strength))),
      }),
      run: ({ data, toolCallId }) => once(context, toolCallId, () => {
        const parsed = parseStoreRef(data.ref)
        return step({ kind: 'note', label: `Noting ${data.ref}`, link: parsed ? storePage(parsed.source, parsed.id) : null }, async () => {
          const { source, id } = refOf(data.ref)
          const client = await store()
          const note = await client.saveNote({
            source, modelId: id, ...(data.version ? { versionId: data.version } : {}), author: SCOUT_AUTHOR, topic: data.topic, verdict: data.verdict, text: data.why,
            ...(data.prompting ? { prompting: data.prompting } : {}), ...(data.strength !== undefined ? { strength: data.strength } : {}),
          }, undefined, context.signal)
          return { output: { ok: true, noted: `${note.modelName}: ${note.verdict} for "${note.topic}"` }, label: `Noted ${note.modelName}: ${note.verdict}`, detail: note.topic, link: storePage(source, note.modelId) }
        })
      }),
    }))

    declare(context, defineTool({
      name: 'download_model', agent: SCOUT,
      description: describe('download_model'),
      input: v.strictObject({ ref, version }),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<{ output: JsonValue }> => {
        const refused = (error: string, extra: Record<string, JsonValue> = {}) => ({ output: { ok: false, error, ...extra } })
        const parsed = parseStoreRef(data.ref)
        if (!parsed) return refused(`"${data.ref}" is not a model ref: write source:id as results give it (civitai:257749, hf:org/repo).`)
        const client = await store()
        let scope: Awaited<ReturnType<typeof groundOf>>
        try { scope = await groundOf(client) } catch (error) { context.signal.throwIfAborted(); return refused(error instanceof Error ? error.message : String(error)) }
        const { ground, engine: lineEngine, title: lineName } = scope
        const page = await readStorePage(client, parsed.source, parsed.id, context.policies.models, { version: data.version, signal: context.signal }).catch((error) => error as Error)
        if (page instanceof Error) { context.signal.throwIfAborted(); return refused(`The page could not be read: ${page.message}`) }
        if (!page.version) return refused('That model has no version to download.')
        const chosen = page.versions.find((item) => item.id === page.version!.id)
        const place = scoutPlace(ground, { kind: chosen?.kind ?? page.kind, family: chosen?.family ?? page.family })
        if (!place.role) return refused(`${page.name} is ${page.kind ? `a ${page.kind}` : 'neither'}, not ${takesWords(ground)} ${lineEngine.label} takes.`)
        // a song model is the music engine's: its fit, catalog and names are that engine's
        const engine = place.role === 'music' && musicEngine ? musicEngine : lineEngine
        if (!place.usable) {
          return refused(place.role === 'model'
            ? isVideoEngine(engine)
              ? `${page.name} is a model of ${place.line ?? 'another family'}, not one ${engine.label} loads.`
              : `${page.name} is a model of ${place.line ?? 'another line'}; this session runs ${lineName}. A model of another line needs a session of its own.`
            : `${page.name} is ${place.role === 'lora' ? 'a LoRA' : place.role === 'control' ? 'a control patch' : place.role === 'music' ? 'a song model' : 'an embedding'} ${engine.label} does not load.`)
        }
        const fit = page.version.fits.find((item) => item.target === engine.target)
        if (!fit || fit.level === 'incompatible') return refused(`${page.name} does not fit ${engine.label}${fit ? `: ${fit.reason}` : ''}.`, { fits: page.version.fits as unknown as JsonValue })
        if (sourceNsfw({ ...page, version: page.versions.find((item) => item.id === page.version?.id)?.name }) && !(await context.services.allowNsfw?.())) return refused(`${page.name} is adult content and this workspace's NSFW setting hides it.`)
        const size = chosen?.size ?? 0
        if (size > scout.downloadBytes) return refused(`${page.name} is ${(size / 1e9).toFixed(1)} GB, over the scout's download limit.`)
        const title = `${page.name}${chosen?.name ? ` · ${chosen.name}` : ''}`
        // a video engine's checkpoint and LoRA fit (FL2VA or Ref2VA, pruned or full, turbo) is noted for the scout to weigh, never a refusal
        const warnings = isVideoEngine(engine) ? checkpointNotes(place.role, `${page.name}\n${chosen?.name ?? ''}\n${page.tags.join(' ')}\n${page.text}`, Boolean(chosen?.family ?? page.family)) : []
        const warned = (output: JsonValue): JsonValue => warnings.length && typeof output === 'object' && output && !Array.isArray(output) ? { ...output, warnings } : output
        if (page.version.installed) return { output: warned(await installedAs(context, engine.id, page.version.ref, title, null, place.role)) }
        const activity = context.record({ kind: 'download', label: `Downloading ${title}`, status: 'running', detail: size ? `${(size / 1e9).toFixed(1)} GB` : null, imageId: null, agent: SCOUT, link: page.page })
        try {
          const job = await downloadFromStore(client, { ref: page.version.ref, title },
            (progress) => context.update(activity, { detail: downloadProgress(progress), progress: { done: progress.progress.bytesDone, total: progress.progress.bytesTotal } }),
            context.signal, { stallMs: scout.stallMs })
          if (job.state !== 'done') {
            context.update(activity, { status: job.state === 'cancelled' ? 'cancelled' : 'failed', detail: job.error ?? job.state })
            return refused(job.error ?? `The download ended: ${job.state}.`)
          }
          context.update(activity, { status: 'done', label: `Downloaded ${title}`, detail: null, progress: null })
          return { output: warned(await installedAs(context, engine.id, page.version.ref, title, job.modelIds, place.role)) }
        } catch (error) {
          context.signal.throwIfAborted()
          const message = error instanceof Error ? error.message : String(error)
          context.update(activity, { status: 'failed', detail: message })
          return refused(`The download failed: ${message}`)
        }
      }),
    }))
  }


  /** What a download (or a model already there) is called in the engine's catalog: the names add_base_lora takes. */
  async function installedAs(context: ToolsetContext, engineId: string, ref: string, title: string, modelIds: string[] | null, role: ScoutRole | null = null): Promise<JsonValue> {
    context.services.refreshImageCatalogs?.()
    // the turn runs what the session resolves to now: a line that had no model runs the one just installed
    await host.refresh?.(context)?.catch(() => {})
    const catalog = await context.services.imageCatalog?.(engineId).catch(() => null)
    const records = new Set(modelIds ?? [])
    const pick = (options: { id: string; name: string; title: string }[]) => options.filter((option) => records.size ? records.has(option.id) : option.title.startsWith(title.split(' · ')[0]))
    const models = pick(catalog?.models ?? []).map((option) => ({ kind: 'model', name: option.name, title: option.title }))
    const loras = pick(catalog?.loras ?? []).map((option) => ({ kind: 'lora', name: option.name, title: option.title }))
    if (host.afterDownload && (models.length || loras.length)) await (async () => host.afterDownload!(context, [...models, ...loras].map((item) => ({ kind: item.kind, name: item.name })), role))().catch(() => {})
    return {
      ok: true, ref, engine: engineId, installed: [...models, ...loras],
      note: models.length || loras.length ? `Installed: ${host.use ?? 'add_base_lora'} take these names.`
        : role === 'control' || role === 'embedding' ? `Installed in the library as a ${role === 'control' ? 'control patch' : 'style embedding'}; the engine's own setup picks it up by name.`
        : 'Installed in the library; the models tool shows it once the library has indexed it.',
    }
  }

  /** The scout as the agent's helper: its instructions (the session's line, what the agent uses, the content it may see) and the agent's two tools for it. */
  async function subagents(context: ToolsetContext): Promise<SubagentDeclaration[]> {
    if (!scouting(context)) return []
    const active = activeOf(host.active(context))
    // a session whose line is gone still gets its scout; its tools then say why they cannot search
    const line = await host.line(context).then((found) => found.title, () => active.summary)
    const nsfw = await context.services.allowNsfw?.() ?? false
    return [{
      id: SCOUT, label: 'Model scout',
      instructions: context.docs.render(DOC, 'Instructions', { line, in_use: active.summary, nsfw }),
      start: { name: 'scout_models', description: context.docs.render(DOC, 'Tool: scout_models', {}) },
      report: { name: 'scout_report', description: context.docs.render(DOC, 'Tool: scout_report', {}) },
      waiting: context.docs.text(DOC, 'Waiting').trim(),
      unreported: context.docs.text(DOC, 'No report').trim(),
      finished: context.docs.text(DOC, 'Finished').trim(),
    }]
  }

  return { scouting, register, subagents }
}
