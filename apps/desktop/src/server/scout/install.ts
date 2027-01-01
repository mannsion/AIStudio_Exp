import type { Job } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { sourceNsfw } from '~/lib/models-policy/policy'
import { downloadFromStore } from '~/server/image-inference/model-store'
import type { ScoutEnv } from './env'
import { pageNotes } from './h3'
import { roleOfFolder } from './library'
import { pageFacts } from './search'
import { allScoutSets, H3_ENGINE, parseModelRef, refText, ScoutProblem } from './rules'

/**
 * Installs one store model into the model library (src/server/scout/): Weightroom downloads it and puts it where ComfyUI reads it.
 * The ref alone says what to fetch, so the fit is Weightroom's own check of the version's files against the engines' targets
 * (`resolve`): what fits MiniMax H3 or an image engine is installed, anything else is refused with the reason. The workspace's NSFW
 * setting and the scout's size limit (`images.scout.downloadBytes`) hold here as they do for searches.
 */

const errorText = (error: unknown) => error instanceof Error ? error.message : String(error)

/** What a caller can show while it installs. */
export type InstallHooks = {
  /** The model and version are chosen and the download is about to start. */
  started?(info: { title: string; bytes: number | null; page: string }): void
  /** The download's job as it moves. */
  progress?(job: Job): void
}

/** One file the library now has for the model: where ComfyUI reads it (`folder`/`name`) and the role it fills on the engine. */
export type InstalledFile = { role: string | null; folder: string; name: string; title: string }

export type InstallResult = {
  ref: string
  title: string
  /** the library had it already; nothing was downloaded */
  already: boolean
  installed: InstalledFile[]
  /** the engines whose targets the files fit */
  engines: string[]
  warnings: string[]
}

/** The library's ComfyUI files for some records: each link's folder and loader name, with the record's title. */
async function filesOf(client: Awaited<ReturnType<ScoutEnv['client']>>, ids: readonly string[], signal?: AbortSignal): Promise<{ folder: string; name: string; title: string }[]> {
  const views = await Promise.all([...new Set(ids)].map((id) => client.model(id, undefined, signal).catch(() => null)))
  return views.flatMap((view) => view ? view.record.links.filter((link) => link.view === 'comfyui').map((link) => ({
    folder: link.folder, name: link.name, title: [view.record.name, view.record.version].filter(Boolean).join(' · '),
  })) : [])
}

/**
 * Installs the model a ref names: the newest Civitai version (`civitai:257749`) or the one named (`civitai:257749@301`), or a Hub repo's
 * file (`hf:org/repo:file.safetensors`; a repo with several files is refused with their paths, since taking them all would download
 * every one). Waits until the download is done. Refusals are `ScoutProblem`s with the sentence to show; the download's own failure
 * reads the same.
 */
export async function installModel(env: ScoutEnv, text: string, hooks: InstallHooks = {}): Promise<InstallResult> {
  const ref = parseModelRef(text)
  const [registry, policies, nsfw] = await Promise.all([env.registry(), env.policies(), env.nsfw()])
  const scout = policies.images.scout
  const sets = allScoutSets(registry)
  if (!sets.length) throw new ScoutProblem('No engine here takes models from the model library.')
  const client = await env.client({ timeoutMs: scout.researchMs })
  const detail = await client.sourceModel(ref.source, ref.id, env.signal).catch((error) => { throw new ScoutProblem(`The page could not be read: ${errorText(error)}`) })
  const wanted = ref.version ? detail.versions.find((item) => item.id === ref.version) : undefined
  // a Hub revision may be a branch or a commit the page does not list; a Civitai version must be one of the page's
  if (ref.version && !wanted && ref.source === 'civitai') {
    throw new ScoutProblem(`${detail.name} has no version ${ref.version}. Its versions: ${detail.versions.slice(0, 8).map((item) => `${item.id} (${item.name})`).join(', ')}.`, `install_model(ref="civitai:${ref.id}")`)
  }
  const version = wanted ?? detail.versions[0]
  if (!version) throw new ScoutProblem('That model has no version to download.')
  if (sourceNsfw({ ...detail, version: version.name }) && !nsfw) throw new ScoutProblem(`${detail.name} is adult content and this workspace's NSFW setting hides it.`)

  // a Hub repo holds many files: one is named, never all of them
  const facts = pageFacts(detail, version.id)
  if (ref.source === 'hf') {
    const list = () => `${facts.files.slice(0, 8).map((file) => `${file.path}${file.bytes ? ` (${(file.bytes / 1e9).toFixed(1)} GB)` : ''}`).join(', ')}${facts.files.length > 8 ? ', …' : ''}`
    const example = facts.files[0] ? `install_model(ref="hf:${ref.id}:${facts.files[0].path}")` : undefined
    if (!ref.path && facts.files.length > 1) throw new ScoutProblem(`${detail.name} holds ${facts.files.length} files; name the one to install. They are: ${list()}.`, example)
    if (ref.path && facts.files.length && !facts.files.some((file) => file.path === ref.path)) throw new ScoutProblem(`${detail.name} has no file "${ref.path}". Its files: ${list()}.`, example)
  }

  const revision = ref.source === 'hf' && ref.version ? ref.version : version.id
  const pinned = `${ref.source}:${ref.id}@${revision}${ref.path ? `:${ref.path}` : ''}`
  const preview = await client.resolve({ ref: pinned }, env.signal).catch((error) => { throw new ScoutProblem(`Its files could not be resolved: ${errorText(error)}`) })

  // Weightroom's own check of the files against every engine's target decides where it belongs
  const byTarget = new Map(sets.map((set) => [set.target, set]))
  const accepted = preview.fits.filter((fit) => fit.level !== 'incompatible' && byTarget.has(fit.target))
  if (!accepted.length) {
    const known = preview.fits.find((fit) => byTarget.has(fit.target))
    throw new ScoutProblem(`${detail.name} fits none of the engines the scout installs for (${sets.map((set) => set.label).join(', ')})${known ? `: ${known.reason}` : ''}.`)
  }
  const fitSets = accepted.map((fit) => byTarget.get(fit.target)!)
  const primary = fitSets.find((set) => set.engine === H3_ENGINE) ?? fitSets[0]

  const selected = preview.resolution.files.filter((file) => preview.resolution.selected.includes(file.path))
  const bytes = selected.length && selected.every((file) => file.size != null) ? selected.reduce((sum, file) => sum + (file.size ?? 0), 0) : null
  if (bytes !== null && bytes > scout.downloadBytes) throw new ScoutProblem(`${detail.name} is ${(bytes / 1e9).toFixed(1)} GB, over the scout's download limit of ${(scout.downloadBytes / 1e9).toFixed(0)} GB.`)

  const kind = preview.resolution.kind
  const role = kind === 'diffusion-model' || kind === 'checkpoint' ? 'model' : kind === 'lora' ? 'lora' : null
  const warnings = primary.video ? pageNotes(role, ref.path ? `${detail.name}\n${ref.path}` : facts.words, Boolean(preview.resolution.family), primary.label) : []
  const title = `${detail.name}${version.name ? ` · ${version.name}` : ''}${ref.path ? ` · ${ref.path.split('/').pop()}` : ''}`
  const named = (files: { folder: string; name: string; title: string }[]): InstalledFile[] => files.map((file) => ({ role: roleOfFolder(primary, file.folder, file.name), ...file }))
  const result = (already: boolean, installed: InstalledFile[]): InstallResult => ({
    ref: refText({ source: ref.source, id: ref.id, version: ref.version, path: ref.path }), title, already, installed, engines: [...new Set(fitSets.map((set) => set.label))], warnings,
  })

  if (Object.keys(preview.installed).length) return result(true, named(await filesOf(client, Object.values(preview.installed), env.signal)))

  hooks.started?.({ title, bytes, page: `${ref.source}/${ref.id}` })
  const job = await downloadFromStore(client, { ref: pinned, title }, (progress) => hooks.progress?.(progress), env.signal ?? new AbortController().signal, { stallMs: scout.stallMs })
  if (job.state !== 'done') throw new ScoutProblem(job.error ?? `The download ended: ${job.state}.`)
  return result(false, named(await filesOf(client, job.modelIds, env.signal)))
}
