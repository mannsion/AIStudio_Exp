/**
 * The downloadable shapes a Hugging Face repo offers (`FileVariant`), from its structure alone —
 * the same artifact detection as `selection.ts`, listing every choice instead of picking one:
 *
 * - a diffusers pipeline (a folder with `model_index.json`) is one entry, components included;
 * - a sharded safetensors model (an `*.safetensors.index.json`) is one entry: index, shards and the
 *   configs next to them;
 * - a GGUF quant is one entry with all its split parts (`-00001-of-00003`), labelled by quant type;
 *   `mmproj` projectors are entries of their own (role `projector`);
 * - every other `.safetensors` file is an entry (ComfyUI-style single files, LoRAs, VAEs).
 *
 * Configs, tokenizers, docs and images belong to no variant ("other files"). The source's default
 * pick (`selectHfFiles`) is marked `recommended` and its group comes first.
 */

import type { FileVariant } from '../../core/mod.ts'
import { compareQuantizations, dirOf, ggufGroups, ggufQuantization, isProjector, mainGgufModel, namePrecision, nameOf } from './quantization.ts'
import {
  bundledFolderFiles, dropNonSafetensorsDuplicates, escapeRegExp, insidePipeline, isBundledAudioFolder, pipelineRoots, selectHfFiles, SHARD_SUFFIX_PATTERN, sidecarsNear,
} from './selection.ts'
import type { HfTreeFileEntry } from './selection.ts'

/** Docs and pictures a pipeline folder may carry; not part of what loads. */
const NOT_WEIGHTS = /\.(md|png|jpe?g|webp|gif|mp4|webm|svg)$|(^|\/)\.gitattributes$/i

function trimSlash(dir: string): string {
  return dir.replace(/\/$/, '')
}

export function hfVariants(entries: readonly HfTreeFileEntry[]): FileVariant[] {
  const paths = entries.map((entry) => entry.path)
  const sizes = new Map(entries.map((entry) => [entry.path, entry.size]))
  const total = (files: string[]) => files.reduce<number | null>((sum, file) => sum === null || sizes.get(file) == null ? null : sum + sizes.get(file)!, 0)
  const claimed = new Set<string>()
  const variants: FileVariant[] = []

  // diffusers pipelines: the folder's index and its component folders
  for (const root of pipelineRoots(paths)) {
    const inside = paths.filter((path) =>
      path.startsWith(root) && !NOT_WEIGHTS.test(path) && (path === `${root}model_index.json` || path.slice(root.length).includes('/'))
    )
    const files = dropNonSafetensorsDuplicates(inside).sort()
    for (const file of inside) claimed.add(file)
    variants.push({
      id: `diffusers:${root}`, label: root ? `${trimSlash(root)} (diffusers)` : 'Diffusers pipeline', group: 'Diffusers', role: 'weights',
      layout: 'diffusers', format: 'diffusers', files, size: total(files),
    })
  }

  // bundled audio/TTS folder repos (e.g. Qwen3-TTS checkpoints with speech_tokenizer/ and configs)
  if (variants.length === 0 && isBundledAudioFolder(paths)) {
    const files = bundledFolderFiles(paths)
    for (const file of files) claimed.add(file)
    variants.push({
      id: 'folder:', label: 'Complete model folder', group: 'Model folder', role: 'weights',
      layout: 'folder', format: 'folder', files, size: total(files),
    })
  }

  // sharded safetensors: an index, its shards, the configs beside it
  for (const index of paths.filter((path) => path.toLowerCase().endsWith('.safetensors.index.json') && !claimed.has(path) && !insidePipeline(path, paths))) {
    const dir = dirOf(index)
    const prefix = nameOf(index).slice(0, -'.safetensors.index.json'.length)
    const pattern = new RegExp(`^${escapeRegExp(prefix)}-\\d+-of-\\d+\\.safetensors$`)
    const shards = paths.filter((path) => dirOf(path) === dir && pattern.test(nameOf(path))).sort()
    for (const file of [index, ...shards]) claimed.add(file)
    const files = [index, ...shards, ...sidecarsNear(dir, paths, new Set([index, ...shards]))]
    const quantization = namePrecision(`${trimSlash(dir)}`) ?? undefined
    variants.push({
      id: `sharded:${index}`, label: `${trimSlash(dir) || prefix} · ${shards.length} shards`, group: trimSlash(dir) || 'Sharded safetensors',
      role: 'weights', layout: 'sharded', format: 'safetensors', ...(quantization ? { quantization } : {}), files, size: total(files),
    })
  }

  // GGUF: one entry per quant (split parts together), grouped by the model they quantize
  const gguf = entries.filter((entry) => entry.path.toLowerCase().endsWith('.gguf') && !claimed.has(entry.path))
  const groups = ggufGroups(gguf)
  const main = mainGgufModel(groups)
  const models = [...new Set([main, ...groups.map((group) => group.model)])].filter((model): model is string => model !== null)
  for (const model of models) {
    for (const group of groups.filter((item) => item.model === model).sort((a, b) => compareQuantizations(a.quantization ?? a.key, b.quantization ?? b.key))) {
      for (const file of group.files) claimed.add(file)
      variants.push({
        id: `gguf:${group.key}`, label: group.quantization ?? nameOf(group.key), group: model, role: 'weights',
        layout: group.files.length > 1 ? 'split' : 'single', format: 'gguf', ...(group.quantization ? { quantization: group.quantization } : {}),
        files: group.files, size: group.size,
      })
    }
  }
  for (const entry of gguf.filter((item) => isProjector(item.path))) {
    claimed.add(entry.path)
    const quantization = ggufQuantization(entry.path)
    variants.push({
      id: `gguf:${entry.path}`, label: quantization ? `Projector ${quantization}` : nameOf(entry.path), group: 'Vision projector', role: 'projector',
      layout: 'single', format: 'gguf', ...(quantization ? { quantization } : {}), files: [entry.path], size: entry.size,
    })
  }

  // single safetensors files (not shards of an index)
  for (const path of paths.filter((item) => item.toLowerCase().endsWith('.safetensors') && !claimed.has(item) && !SHARD_SUFFIX_PATTERN.test(item)).sort()) {
    const quantization = namePrecision(path)
    variants.push({
      id: `file:${path}`, label: nameOf(path), group: trimSlash(dirOf(path)) || 'Files', role: 'weights', layout: 'single',
      format: 'safetensors', ...(quantization ? { quantization } : {}), files: [path], size: sizes.get(path) ?? null,
    })
  }

  // the default pick, and its group first (projectors stay last)
  const selected = new Set(selectHfFiles([...entries]).selected)
  for (const variant of variants) if (variant.files.length > 0 && variant.files.every((file) => selected.has(file))) variant.recommended = true
  const first = variants.find((variant) => variant.recommended && variant.role === 'weights')?.group
  const rank = (variant: FileVariant) => variant.role === 'projector' ? 2 : variant.group === first ? 0 : 1
  return variants.map((variant, index) => ({ variant, index }))
    .sort((a, b) => rank(a.variant) - rank(b.variant) || a.index - b.index)
    .map(({ variant }) => variant)
}
