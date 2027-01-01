import type { EnsureItem } from '../server/src/contract.ts'
import type { ViewLink } from '../core/src/types.ts'

/**
 * `weightroom ensure <manifest.json>`'s file format:
 *
 *   {
 *     "view"?: "comfyui" | "llm",                      // default placement view (default comfyui)
 *     "models": [
 *       {
 *         "ref": "hf:org/repo" | "civitai:1@2" | …,     // omit only when "sha256" is given (checked, never fetched)
 *         "as": "<folder>/<name>",                      // splits at the first '/' into link.folder / link.name
 *         "files"?: ["a.safetensors", "sub/"],          // a trailing '/' means every file under that repo folder
 *         "exclude"?: ["*​/unet/diffusion_pytorch_model.bin"],
 *         "folder"?: true,                              // -> asFolder (keep the selection as one directory model)
 *         "sha256"?: "…",                                // verified after download; also finds an already-stored file to link
 *         "unsafe"?: true,                               // -> allowUnsafe (pickle formats)
 *         "title"?: "shown in the job list"
 *       }
 *     ]
 *   }
 *
 * Factored out of `main.ts` so it can be unit tested without running the CLI.
 */

type ManifestModel = {
  ref?: unknown
  as?: unknown
  files?: unknown
  exclude?: unknown
  folder?: unknown
  sha256?: unknown
  unsafe?: unknown
  title?: unknown
}

type ManifestFile = { view?: unknown; models?: unknown }

function stringArray(value: unknown, field: string, index: number): string[] | undefined {
  if (value === undefined) return undefined
  if (!Array.isArray(value) || value.some((item) => typeof item !== 'string')) {
    throw new Error(`manifest: models[${index}].${field} must be an array of strings`)
  }
  return value as string[]
}

/** Parses and validates a manifest's JSON into the `EnsureItem[]` the ensure flow consumes. */
export function parseManifest(json: unknown): EnsureItem[] {
  const manifest = json as ManifestFile
  if (!manifest || typeof manifest !== 'object') throw new Error('manifest: expected a JSON object')
  const view = manifest.view ?? 'comfyui'
  if (view !== 'comfyui' && view !== 'llm') throw new Error(`manifest: "view" must be "comfyui" or "llm" (got ${JSON.stringify(manifest.view)})`)
  if (!Array.isArray(manifest.models) || manifest.models.length === 0) throw new Error('manifest: "models" must be a non-empty array')

  return manifest.models.map((raw, index) => {
    const model = raw as ManifestModel
    if (model.ref !== undefined && typeof model.ref !== 'string') throw new Error(`manifest: models[${index}].ref must be a string`)
    if (typeof model.as !== 'string' || !model.as) throw new Error(`manifest: models[${index}].as is required ("<folder>/<name>")`)
    const slash = model.as.indexOf('/')
    if (slash <= 0 || slash === model.as.length - 1) throw new Error(`manifest: models[${index}].as must be "<folder>/<name>" (got ${JSON.stringify(model.as)})`)
    if (model.sha256 !== undefined && typeof model.sha256 !== 'string') throw new Error(`manifest: models[${index}].sha256 must be a string`)
    if (!model.ref && !model.sha256) throw new Error(`manifest: models[${index}] needs "ref" (or "sha256" alone, for a dryRun-only check)`)
    if (model.title !== undefined && typeof model.title !== 'string') throw new Error(`manifest: models[${index}].title must be a string`)

    const link: ViewLink = { view, folder: model.as.slice(0, slash), name: model.as.slice(slash + 1) }
    const files = stringArray(model.files, 'files', index)
    const exclude = stringArray(model.exclude, 'exclude', index)

    return {
      ...(typeof model.ref === 'string' ? { ref: model.ref } : {}),
      link,
      ...(files ? { files } : {}),
      ...(exclude ? { exclude } : {}),
      ...(model.folder ? { asFolder: true } : {}),
      ...(typeof model.sha256 === 'string' ? { sha256: model.sha256 } : {}),
      ...(model.unsafe ? { allowUnsafe: true } : {}),
      ...(typeof model.title === 'string' ? { title: model.title } : {}),
    }
  })
}
