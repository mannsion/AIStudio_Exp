import { engineRegistry } from '~/lib/engines'
import type { H3Options } from '~/lib/h3/types'
import { checkpointTask, loraRecipe, weightFormat } from '~/server/scout/h3'
import { installedModels } from '~/server/scout/library'
import { mapLimit } from '~/server/scout/pool'
import { H3_ENGINE, scoutSet } from '~/server/scout/rules'

/**
 * The installed MiniMax H3 files Video › Scripts offers: checkpoints (with their task, format and size, and the pinned ones not yet
 * fetched) and LoRAs (with their pages' recommendations and fit). The files come from Weightroom through the shared model scout
 * (src/server/scout/), so the NSFW setting hides here what it hides everywhere.
 */

/** How long a LoRA's page or header is kept before it is read again. */
const MEMORY_MS = 60_000
/** LoRA pages and headers read at once. */
const LANES = 6

type ManifestEntry = { as: string; title?: string; convert?: unknown }

/** The tensor names that mark a LoRA made on the full build: the AdaLN projections the pruned checkpoints lack. */
const ADALN = /ada_?ln/i

const base = (path: string) => path.split('/').pop() ?? path
const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase()
const errorText = (error: unknown) => error instanceof Error ? error.message : String(error)

/** A pinned title without its trailing parenthesis. */
const plainTitle = (title: string) => title.replace(/\s*\([^)]*\)\s*$/, '').trim() || title

/** "4,531,220,608 bytes" in a pinned title. */
function titleBytes(title: string | undefined): number | null {
  const match = title ? /([\d,]{7,})\s*bytes/.exec(title) : null
  return match ? Number(match[1].replaceAll(',', '')) || null : null
}

/** The median weight a LoRA's own example images give it, when they name it. */
function exampleStrength(docs: { loras: { name: string; weight: number | null }[] }, name: string, title: string): number | null {
  const plain = (text: string) => text.toLowerCase().replace(/\.[a-z0-9]+$/, '').replace(/[^a-z0-9]+/g, '')
  const mine = [plain(name.split('/').pop() ?? name), plain(title)].filter((text) => text.length >= 5)
  const found = docs.loras.find((entry) => {
    const theirs = plain(entry.name)
    return theirs.length >= 5 && mine.some((text) => text.includes(theirs) || theirs.includes(text))
  })
  return found?.weight ?? null
}

/** The diffusion models the manifest pins for MiniMax H3 (any stage of the engine), by file name. */
function pinnedCheckpoints(stages: Record<string, ManifestEntry[]>) {
  const found: { name: string; title: string; stage: string; bytes: number | null }[] = []
  for (const [stage, items] of Object.entries(stages)) {
    if (!stage.startsWith(H3_ENGINE)) continue
    for (const item of items) {
      if (item.convert || !/^(?:diffusion_models|checkpoints)\//.test(item.as)) continue
      found.push({ name: base(item.as), title: plainTitle(item.title ?? base(item.as)), stage, bytes: titleBytes(item.title) })
    }
  }
  return found
}

const memory = new Map<string, { at: number; value: Promise<unknown> }>()

/** A page or header read once per `MEMORY_MS`. */
function remember<T>(key: string, ttl: number, compute: () => Promise<T>): Promise<T> {
  const hit = memory.get(key)
  if (hit && Date.now() - hit.at < ttl) return hit.value as Promise<T>
  const value = compute().then((found) => {
    if (found === null && memory.get(key)?.value === value) memory.delete(key)
    return found
  }, (error) => {
    if (memory.get(key)?.value === value) memory.delete(key)
    throw error
  })
  memory.set(key, { at: Date.now(), value })
  return value
}

async function loraPage(lora: { id: string; name: string; title: string }, policies: Parameters<typeof import('~/server/image-inference/model-docs').modelDocsFor>[2]) {
  const [{ modelDocsFor }, { weightroom }] = await Promise.all([import('~/server/image-inference/model-docs'), import('~/server/weightroom/client')])
  const found = await modelDocsFor(weightroom(), lora.id, policies)
  if (!found) return null
  const assistant = found.profile?.loraStrength?.value.recommended ?? null
  return { text: found.docs.text, sampling: found.sampling ?? null, recommended: assistant ?? exampleStrength(found.docs, lora.name, lora.title) }
}

async function loraAdaln(id: string): Promise<boolean | null> {
  const { weightroom } = await import('~/server/weightroom/client')
  try {
    const { files } = await weightroom().tensors(id)
    return files.some((file) => file.tensors.some((tensor) => ADALN.test(tensor.name)))
  } catch { return null }
}

async function manifestStages(): Promise<Record<string, ManifestEntry[]>> {
  const { readJson, repositoryGatePaths } = await import('~/server/models-gate/requirements')
  const manifest = await readJson(repositoryGatePaths().comfyModels) as { stages?: Record<string, ManifestEntry[]> }
  return manifest.stages ?? {}
}

/** The installed MiniMax H3 checkpoints and LoRAs. */
export async function h3Options(): Promise<H3Options> {
  const [{ readCatalog }, { readPolicies }, { weightroom }, { modelPolicy }] = await Promise.all([
    import('~/server/catalog/store'), import('~/server/policies/store'), import('~/server/weightroom/client'), import('~/server/models-policy/policy'),
  ])
  const [catalog, policies] = await Promise.all([readCatalog(), readPolicies()])
  const registry = engineRegistry(catalog)
  if (!registry.video.find((item) => item.id === H3_ENGINE)) throw new Error(`The ${H3_ENGINE} engine is not declared.`)
  const set = scoutSet(registry, H3_ENGINE)
  const [files, stages] = await Promise.all([
    modelPolicy().then(async (policy) => await installedModels(weightroom(), set, ['model', 'lora'], policy.allowed)),
    manifestStages().catch((error) => { console.warn(`[video] the model manifest could not be read: ${errorText(error)}`); return {} as Record<string, ManifestEntry[]> }),
  ])
  const of = (role: string) => files.filter((file) => file.role === role)

  const pinned = pinnedCheckpoints(stages)
  const installed = of('model').map((model): H3Options['checkpoints'][number] => ({
    name: model.name, title: model.title, task: checkpointTask(`${model.name} ${model.title} ${(model.tags ?? []).join(' ')}`) ?? 'unknown',
    format: weightFormat(model.name) ?? model.format ?? 'unknown', bytes: model.bytes, installed: true, stage: pinned.find((item) => same(item.name, base(model.name)))?.stage ?? null,
  }))
  const missing = pinned.filter((item) => !installed.some((model) => same(base(model.name), item.name))).map((item): H3Options['checkpoints'][number] => ({
    name: item.name, title: item.title, task: checkpointTask(`${item.name} ${item.title}`) ?? 'unknown', format: weightFormat(item.name) ?? 'unknown', bytes: item.bytes,
    installed: false, stage: item.stage,
  }))

  const loras = await mapLimit(of('lora'), LANES, async (lora): Promise<H3Options['loras'][number]> => {
    const [page, adaln] = await Promise.all([
      remember(`page:${lora.id}`, policies.models.docsCacheMs ?? MEMORY_MS, () => loraPage(lora, policies.models).catch(() => null)),
      remember(`adaln:${lora.id}`, policies.models.docsCacheMs ?? MEMORY_MS, () => loraAdaln(lora.id)),
    ])
    const recipe = loraRecipe({ name: lora.name, title: lora.title, text: page?.text ?? '', sampling: page?.sampling ?? null, recommended: page?.recommended ?? null })
    return {
      name: lora.name, title: lora.title, trigger: lora.triggerWords, ...recipe, ...lora.nsfw ? { nsfw: true } : {},
      fit: adaln === null ? 'unknown' : adaln ? 'full-build' : 'any', page: lora.page ? `/browse/${lora.page}?standalone=1` : null,
    }
  })

  return { checkpoints: [...installed.sort((a, b) => a.title.localeCompare(b.title)), ...missing], loras }
}
