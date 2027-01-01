import * as v from 'valibot'
import { engineRegistry } from '~/lib/engines'
import { formatBytes } from '~/lib/utils'
import { defineTool, once, type AgentTool, type AgentToolResult, type JsonValue } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { downloadProgress } from '~/server/image-inference/model-store'
import type { ScoutEnv } from './env'
import { weightFormat } from './h3'
import { installModel } from './install'
import { H3_ENGINE, roleWords, SCOUT_KINDS, ScoutProblem, setForKind } from './rules'
import { searchModels, type ScoutEntry } from './search'

/**
 * The model scout tools: `scout_models` searches the model stores (Civitai, the Hugging Face Hub)
 * for MiniMax H3's checkpoints, LoRAs, text encoders and VAEs and for any image engine's models and LoRAs, and answers a short list;
 * `install_model` downloads one. Both go through Weightroom's API (src/server/scout/), within the workspace's NSFW setting and the
 * scout's size limit, and nothing is switched or chosen for the user: an install only puts the file where ComfyUI reads it. The
 * video agents offer them (`videoScoutTools(context)`), listed by name in its catalog entry like any tool.
 */

export const SCOUT_TOOL_NAMES = ['scout_models', 'install_model'] as const
export type ScoutToolName = (typeof SCOUT_TOOL_NAMES)[number]

/**
 * The two tools' descriptions as the toolset doc seeds them (`## Tool: scout_models`, `## Tool: install_model`), with an Example
 * each. `h3` is MiniMax H3's name and `engines` the image engines' ids, both from the catalog.
 */
export function videoScoutDocs(names: { h3: string; engines: readonly string[] }): Record<ScoutToolName, string> {
  const engines = names.engines.join(', ') || 'none'
  return {
    scout_models: `Look in the model stores (Civitai by default, the Hugging Face Hub with source "hf") for files you could install, and get a short list. kind says what: "checkpoint" (a ${names.h3} checkpoint: FL2VA for first and last frames, Ref2VA for references, FastH3 or a merge, any quantization), "lora" (a ${names.h3} LoRA: turbo, style, motion, character), "encoder" (the Qwen3-VL-32B text encoder ${names.h3} reads its words with; Hub only), "vae" (the video or audio VAE of ${names.h3}; Hub only), "image-model" or "image-lora" (a picture model or LoRA for an image engine, named in engine: ${engines}). query is your words, a name, a style or a task such as FL2VA; leave it out for the best rated. Each hit has its ref (what install_model takes), title, role, family, size, whether it is adult content or installed already, how it is received, its trigger words, the task its page says it was made for (made_for) and what the model library's research notes say; a Hub hit is one file of a repo, its ref ending in the file's path. The workspace's NSFW setting decides what can appear: with it off no adult model is listed. Nothing is downloaded. Example: \`scout_models(kind="lora", query="turbo 8 step")\`, \`scout_models(kind="image-model", engine="sdxl", query="anime")\`, \`scout_models(kind="encoder")\``,
    install_model: `Download one model into the model library and wait until it is installed, with its progress shown. ref is a hit's ref from scout_models (\`civitai:257749\`; \`civitai:257749@301\` for a version; \`hf:org/repo:file.safetensors\` for one file of a Hub repo); a Civitai or Hub link works too. The library puts the file where ComfyUI reads it; nothing is switched on for you. It refuses a model that fits neither ${names.h3} nor an image engine, adult content the workspace hides, a download over the size limit, and a Hub repo with several files (it lists them: name one). Answers with the installed file names, which are what a checkpoint, LoRA, encoder or VAE choice takes. A bf16, fp16 or fp8 ${names.h3} checkpoint runs as its INT8 ConvRot copy, made once the first time it runs. Example: \`install_model(ref="civitai:257749")\`, \`install_model(ref="hf:lightx2v/Minimax-h3-Turbo:minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")\``,
  }
}

/** The scout over the agent's turn: its model store, catalog, NSFW setting and policies. */
function toolEnv(context: ToolsetContext): ScoutEnv {
  return {
    client: async (options) => {
      if (!context.services.modelStore) throw new ScoutProblem('The model library is not available to this agent.')
      return await context.services.modelStore(options)
    },
    registry: async () => engineRegistry(context.catalog),
    nsfw: async () => await context.services.allowNsfw?.() ?? false,
    policies: async () => context.policies,
    signal: context.signal,
  }
}

type Done = { output: JsonValue; label: string; detail?: string | null; link?: string | null }

/**
 * One step of the turn's log: running, then done with what it found, or failed with why. A refusal is the tool's answer
 * (`{ ok: false, error, fix }`), never a thrown error the model cannot read; only the turn ending (an abort) is rethrown.
 */
async function step(context: ToolsetContext, start: { kind: string; label: string; link?: string | null }, work: (activity: string) => Promise<Done>): Promise<AgentToolResult> {
  const activity = context.record({ kind: start.kind, label: start.label, status: 'running', detail: null, imageId: null, link: start.link ?? null })
  try {
    const done = await work(activity)
    context.update(activity, { status: 'done', label: done.label, detail: done.detail ?? null, progress: null, ...(done.link !== undefined ? { link: done.link } : {}) })
    return { output: done.output }
  } catch (error) {
    context.signal.throwIfAborted()
    const message = error instanceof Error ? error.message : String(error)
    context.update(activity, { status: 'failed', detail: message, progress: null })
    return { output: { ok: false, error: message, ...(error instanceof ScoutProblem && error.fix ? { fix: error.fix } : {}) } }
  }
}

/** A found model as the agent reads it. */
function entryJson(entry: ScoutEntry): Record<string, JsonValue> {
  return {
    ref: entry.ref, title: entry.title, role: entry.role, engine: entry.engine,
    ...(entry.kind ? { kind: entry.kind } : {}), ...(entry.familyLabel ? { family: entry.familyLabel } : {}), ...(entry.fit ? { fit: entry.fit } : {}),
    ...(entry.bytes ? { size: formatBytes(entry.bytes) } : {}), nsfw: entry.nsfw, installed: entry.installed,
    ...(entry.task ? { made_for: entry.task } : {}), ...(entry.format ? { format: entry.format } : {}),
    ...(entry.creator ? { by: entry.creator } : {}), ...(entry.base ? { base: entry.base } : {}),
    ...(entry.downloads ? { downloads: entry.downloads } : {}), ...(entry.rating ? { rating: entry.rating, ...(entry.rated ? { rated: entry.rated } : {}) } : {}),
    ...(entry.updated ? { updated: entry.updated } : {}), ...(entry.triggers.length ? { trigger_words: entry.triggers } : {}),
    ...(entry.notes ? { notes: entry.notes } : {}), ...(entry.warnings.length ? { warnings: entry.warnings } : {}), page: entry.page,
  }
}

/** The weight formats ComfyUI converts to INT8 ConvRot on the first run of an H3 checkpoint. */
const CONVERTED = new Set(['bf16', 'fp16', 'fp32', 'fp8', 'fp8_scaled'])

/**
 * `scout_models` and `install_model` for one turn. They are `AgentTool`s like any toolset's: the catalog entry that lists their names
 * offers them (`useConfiguredTool`). `describe` words them from the toolset doc when the agent's docs have the sections; without it
 * the descriptions are `videoScoutDocs`'.
 */
export function videoScoutTools(context: ToolsetContext, describe?: (tool: ScoutToolName) => string): AgentTool[] {
  const env = toolEnv(context)
  const registry = engineRegistry(context.catalog)
  const docs = videoScoutDocs({ h3: registry.video.find((item) => item.id === H3_ENGINE)?.label ?? H3_ENGINE, engines: registry.image.map((item) => item.id) })
  const limits = context.policies.validation

  const scoutModels = defineTool({
    name: 'scout_models',
    description: describe?.('scout_models') ?? docs.scout_models,
    input: v.strictObject({
      query: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.queryChars))),
      kind: v.picklist(SCOUT_KINDS),
      engine: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.identifierChars))),
      source: v.optional(v.picklist(['civitai', 'hf'])),
    }),
    aliases: { query: ['q', 'search', 'words', 'text'], kind: ['type', 'what'], engine: ['image_engine'], source: ['store'] },
    run: ({ data, toolCallId }) => once(context, toolCallId, () => {
      // H3's text encoder and VAEs are Hub files; everything else is searched on Civitai unless the call says otherwise
      const source = data.source ?? (data.kind === 'encoder' || data.kind === 'vae' ? 'hf' : 'civitai')
      const where = `${source === 'hf' ? 'the Hugging Face Hub' : 'Civitai'}${data.query ? ` for "${data.query}"` : ''}`
      return step(context, { kind: 'search', label: `Searching ${where}` }, async () => {
        const { set, roles } = setForKind(registry, data.kind, data.engine)
        const result = await searchModels(env, { set, roles, query: data.query ?? '', source })
        const what = `${roles.map((role) => roleWords(role, set.roles[role]?.label)).join(' and ')} of ${set.label}`
        const titles = result.entries.slice(0, 4).map((entry) => entry.title).join(' · ') || null
        return {
          output: {
            looked_for: what, source, content: result.content, ...(result.query !== (data.query ?? '') ? { searched_for: result.query } : {}),
            hits: result.entries.map(entryJson),
            ...(result.leftOut ? { left_out: `${result.leftOut} of another family, kind or role, or outside the content this workspace allows` } : {}),
            ...(result.entries.length
              ? { next: 'install_model(ref=...) installs a hit by its ref.' }
              : { tip: 'Nothing matched: try fewer or other words, or no words for the best rated.' }),
          },
          label: `Searched ${where} (${what}): ${result.entries.length} found`, detail: titles, link: result.link,
        }
      })
    }),
  })

  const installModelTool = defineTool({
    name: 'install_model',
    description: describe?.('install_model') ?? docs.install_model,
    input: v.strictObject({ ref: v.pipe(v.string(), v.trim(), v.minLength(3), v.maxLength(limits.pathChars)) }),
    aliases: { ref: ['model', 'id', 'url', 'link'] },
    run: ({ data, toolCallId }) => once(context, toolCallId, () => step(context, { kind: 'download', label: `Installing ${data.ref}` }, async (activity) => {
      const done = await installModel(env, data.ref, {
        started: (info) => context.update(activity, { label: `Downloading ${info.title}`, detail: info.bytes ? formatBytes(info.bytes) : null, link: info.page }),
        progress: (job) => context.update(activity, { detail: downloadProgress(job), progress: { done: job.progress.bytesDone, total: job.progress.bytesTotal } }),
      })
      // the engines' lists read the library again
      context.services.refreshImageCatalogs?.()
      const roles = new Set(done.installed.map((file) => file.role))
      const copy = done.installed.some((file) => file.role === 'model' && CONVERTED.has(weightFormat(file.name) ?? ''))
      const note = !done.installed.length ? 'Installed in the model library.'
        : roles.has('model') ? `Installed: its file name is what a checkpoint choice takes.${copy ? ' It runs as its INT8 ConvRot copy, made once the first time it runs.' : ''}`
        : roles.has('lora') ? 'Installed: its file name is what a LoRA choice takes.'
        : roles.has('text-encoder') || roles.has('vae') || roles.has('audio-vae') ? 'Installed: its file name is what the shot\'s files setting takes.'
        : 'Installed in the model library.'
      return {
        output: {
          ok: true, ref: done.ref, title: done.title, ...(done.already ? { already_installed: true } : {}),
          installed: done.installed.map((file) => ({ ...(file.role ? { role: file.role } : {}), name: file.name, folder: file.folder, title: file.title })),
          fits: done.engines, ...(done.warnings.length ? { warnings: done.warnings } : {}), note,
        },
        label: `${done.already ? 'Already installed' : 'Installed'} ${done.title}`, detail: done.installed.map((file) => file.name).join(', ') || null,
      }
    })),
  })

  return [scoutModels, installModelTool]
}
