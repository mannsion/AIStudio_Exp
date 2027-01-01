/**
 * Default file selection for a Hugging Face repo tree — by **artifact detection** (what shape of
 * repo is this: diffusers folder, sharded safetensors, GGUF quants, a single file), never by
 * family/model-name branching. See docs/design.md §6 and the package-level task notes.
 */

import { type GgufGroup, ggufGroups, ggufQuantization, isProjector, mainGgufModel } from './quantization.ts'

export type HfTreeFileEntry = { path: string; size: number | null }

export type HfSelection = {
  kind: 'diffusers' | 'folder' | 'sharded-safetensors' | 'gguf' | 'single' | 'none'
  selected: string[]
}

const WEIGHT_EXTENSIONS = ['.safetensors', '.bin', '.pt', '.ckpt', '.pth', '.msgpack']
const SIDECAR_EXTENSIONS = ['.json', '.txt', '.jinja']
const FOLDER_SKIP_PATTERN = /(^|\/)(\.[^/]+|readme(\.[^/]*)?|license(\.[^/]*)?|notice(\.[^/]*)?)$|\.(md|png|jpe?g|webp|gif|mp4|webm|svg|wav|mp3|flac)$/i

/** Whether a Hugging Face repo tree is a bundled speech/TTS folder model (e.g. Qwen3-TTS: root config.json + model.safetensors + speech_tokenizer/ or audio_tokenizer/, or standalone speech tokenizer config.json + configuration.json + preprocessor_config.json + model.safetensors). */
export function isBundledAudioFolder(paths: readonly string[]): boolean {
  const hasRootConfig = paths.includes('config.json')
  const hasRootWeights = paths.some((p) => !p.includes('/') && /^model(\.[a-z0-9_-]+)?\.safetensors$/i.test(p))
  if (!hasRootConfig || !hasRootWeights) return false
  const hasSpeechSubdir = paths.some((p) => /^(speech_tokenizer|audio_tokenizer)\//.test(p))
  const isStandaloneCodec = paths.includes('configuration.json') && paths.includes('preprocessor_config.json')
  return hasSpeechSubdir || isStandaloneCodec
}

/** Loadable files of a bundled folder repo (weights + configs + tokenizers, no READMEs/dotfiles/media). */
export function bundledFolderFiles(paths: readonly string[]): string[] {
  return dropNonSafetensorsDuplicates(paths.filter((p) => !FOLDER_SKIP_PATTERN.test(p))).sort()
}

function dirOf(path: string): string {
  const slash = path.lastIndexOf('/')
  return slash === -1 ? '' : path.slice(0, slash + 1)
}

function weightStemAndExt(path: string): { stem: string; ext: string } | null {
  const lower = path.toLowerCase()
  for (const ext of WEIGHT_EXTENSIONS) {
    if (lower.endsWith(ext)) return { stem: path.slice(0, path.length - ext.length), ext }
  }
  return null
}

/**
 * Within a diffusers folder, the same logical weight is sometimes shipped as both a pytorch pickle
 * (`.bin`/`.pt`/flax `.msgpack`) and a `.safetensors` file (same directory, same base name). Keep
 * only the safetensors copy when one exists; keep whatever's there otherwise (e.g. a flax-only or
 * pickle-only component still needs its file to make the pipeline loadable).
 */
export function dropNonSafetensorsDuplicates(paths: string[]): string[] {
  const groups = new Map<string, string[]>()
  const passthrough: string[] = []
  for (const path of paths) {
    const parsed = weightStemAndExt(path)
    if (!parsed) {
      passthrough.push(path)
      continue
    }
    const list = groups.get(parsed.stem) ?? []
    list.push(path)
    groups.set(parsed.stem, list)
  }
  const kept = [...passthrough]
  for (const variants of groups.values()) {
    const safetensor = variants.find((p) => p.toLowerCase().endsWith('.safetensors'))
    kept.push(safetensor ?? variants[0])
    if (!safetensor && variants.length > 1) kept.push(...variants.slice(1))
  }
  return kept
}

export function sidecarsNear(dir: string, paths: string[], exclude: Set<string>): string[] {
  return paths.filter((path) => {
    if (exclude.has(path)) return false
    if (!path.startsWith(dir)) return false
    if (path.slice(dir.length).includes('/')) return false // same directory only
    return SIDECAR_EXTENSIONS.some((ext) => path.toLowerCase().endsWith(ext))
  })
}

/** Folders holding a diffusers pipeline (a `model_index.json`), '' for the repo root. */
export function pipelineRoots(paths: readonly string[]): string[] {
  return paths.filter((path) => path === 'model_index.json' || path.endsWith('/model_index.json')).map(dirOf)
}

/** A file in a component folder below a pipeline root (`transformer/…` next to a root `model_index.json`). */
export function insidePipeline(path: string, paths: readonly string[]): boolean {
  const dir = dirOf(path)
  return pipelineRoots(paths).some((root) => dir !== root && dir.startsWith(root))
}

export function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/**
 * Diffusers saves a single component (a VAE, a text encoder) standalone the same way it saves one
 * inside a pipeline folder: `config.json` + `diffusion_pytorch_model(.variant)?.safetensors` (or
 * `model(.variant)?.safetensors` for some component types). When that pair sits at a repo's root
 * next to an unrelated, differently-named root checkpoint (`stabilityai/sdxl-vae`: `config.json` +
 * `diffusion_pytorch_model.safetensors` *and* `sdxl_vae.safetensors`), the differently-named file
 * is what a consumer like ComfyUI actually loads — the component pair is a duplicate of the same
 * weights in diffusers' own layout, not a second artifact.
 */
const DIFFUSERS_COMPONENT_PATTERNS = [
  /^diffusion_pytorch_model(\.[a-z0-9_-]+)?\.safetensors$/i,
  /^model(\.[a-z0-9_-]+)?\.safetensors$/i,
]
export const SHARD_SUFFIX_PATTERN = /-\d{5}-of-\d{5}\.safetensors$/i

/** Root-level `.safetensors` files that are plausibly *the* artifact on their own — not a shard,
 *  and not a diffusers component duplicate (when a root `config.json` confirms that reading). */
function rootSingleCandidates(entries: HfTreeFileEntry[]): HfTreeFileEntry[] {
  const hasRootConfig = entries.some((e) => e.path === 'config.json')
  return entries.filter((e) => {
    if (e.path.includes('/')) return false
    if (!e.path.toLowerCase().endsWith('.safetensors')) return false
    if (SHARD_SUFFIX_PATTERN.test(e.path)) return false
    if (hasRootConfig && DIFFUSERS_COMPONENT_PATTERNS.some((re) => re.test(e.path))) return false
    return true
  })
}

/** Largest file wins (the real artifact over a pruned/partial sibling); ties broken by the
 *  shortest name, then lexicographically — so the choice is always deterministic. */
function pickLargest(entries: HfTreeFileEntry[]): string {
  const [best] = [...entries].sort((a, b) => {
    const sizeDiff = (b.size ?? -1) - (a.size ?? -1)
    if (sizeDiff !== 0) return sizeDiff
    if (a.path.length !== b.path.length) return a.path.length - b.path.length
    return a.path < b.path ? -1 : a.path > b.path ? 1 : 0
  })
  return best.path
}

/** The quant picked by default, best first (exact GGUF quant labels — llama.cpp's and unsloth's names). */
const PREFERRED_GGUF_QUANTS = ['Q4_K_M', 'UD-Q4_K_XL', 'Q4_K_XL', 'Q4_K_S', 'Q5_K_M', 'UD-Q5_K_XL', 'Q8_0']
/** The projector picked by default when a repo ships it in several precisions. */
const PREFERRED_PROJECTORS = ['F16', 'BF16', 'F32', 'Q8_0']

function selectGgufQuant(groups: GgufGroup[]): GgufGroup | null {
  for (const label of PREFERRED_GGUF_QUANTS) {
    const match = groups.find((group) => group.quantization === label)
    if (match) return match
  }
  // names the quant parser can't read: the old substring match still finds the usual ones
  for (const label of PREFERRED_GGUF_QUANTS) {
    const match = groups.find((group) => group.key.toUpperCase().includes(label))
    if (match) return match
  }
  let smallest: GgufGroup | null = null
  for (const group of groups) {
    if (smallest == null || (group.size ?? Infinity) < (smallest.size ?? Infinity)) smallest = group
  }
  return smallest
}

function selectProjector(paths: string[]): string | null {
  for (const label of PREFERRED_PROJECTORS) {
    const match = paths.find((path) => ggufQuantization(path) === label)
    if (match) return match
  }
  return paths[0] ?? null
}

/**
 * Picks the default artifact from a repo's file tree (already filtered to `type: 'file'` entries).
 *
 * Order matters: sharded safetensors and GGUF are unambiguous structural signals, checked first so
 * an unrelated root `.safetensors` file living alongside them (e.g. a repo that ships a sharded
 * LLM plus a small side-artifact) can never hijack the selection. Only once those are ruled out
 * does a root single-file checkpoint/VAE get a chance to preempt a `model_index.json` diffusers
 * reading — that preemption is what `rootSingleCandidates` exists for (see its doc comment).
 */
export function selectHfFiles(entries: HfTreeFileEntry[]): HfSelection {
  const paths = entries.map((e) => e.path)

  // 1. Sharded safetensors: an index file plus its numbered shards, plus small sidecar configs
  //    living next to the index (tokenizer/config json/txt — never the whole repo). An index inside
  //    a diffusers pipeline's component folder (`transformer/…index.json` under a `model_index.json`)
  //    is part of that pipeline, not a model of its own.
  const indexPath = paths.find((p) => p.toLowerCase().endsWith('.safetensors.index.json') && !insidePipeline(p, paths))
  if (indexPath) {
    const dir = dirOf(indexPath)
    const base = indexPath.slice(dir.length)
    const prefix = base.slice(0, base.length - '.safetensors.index.json'.length)
    const shardPattern = new RegExp(`^${escapeRegExp(prefix)}-\\d+-of-\\d+\\.safetensors$`)
    const shards = paths.filter((p) => p.startsWith(dir) && shardPattern.test(p.slice(dir.length)))
    const selected = [indexPath, ...shards]
    const sidecars = sidecarsNear(dir, paths, new Set(selected))
    return { kind: 'sharded-safetensors', selected: [...selected, ...sidecars] }
  }

  // 2. GGUF: one quant of the repo's main model (the one offered in the most quants — not a draft
  //    head or an extra shipped beside it) by preference order (Q4_K_M, …, Q8_0, else the
  //    smallest), with all its split parts, plus one `mmproj*` vision projector (a separate
  //    artifact the same target needs alongside it).
  const ggufFiles = entries.filter((e) => e.path.toLowerCase().endsWith('.gguf'))
  if (ggufFiles.length > 0) {
    const groups = ggufGroups(ggufFiles)
    const main = mainGgufModel(groups)
    const quant = selectGgufQuant(groups.filter((group) => group.model === main))
    const projector = selectProjector(ggufFiles.filter((f) => isProjector(f.path)).map((f) => f.path))
    const selected = [...(quant?.files ?? []), ...(projector ? [projector] : [])]
    return { kind: 'gguf', selected }
  }

  // 3. A root checkpoint/VAE file, possibly alongside its own diffusers-component duplicate or an
  //    unrelated diffusers pipeline folder — the single file is what a target like ComfyUI loads,
  //    so it wins over "the whole repo" even when a `model_index.json` is also present.
  const rootSingles = rootSingleCandidates(entries)
  if (rootSingles.length > 0) return { kind: 'single', selected: [pickLargest(rootSingles)] }

  // 4. Diffusers folder: a root `model_index.json` means "the whole repo is the artifact",
  //    minus pickle/flax duplicates of a file that also exists as safetensors; a pipeline in a
  //    folder (`<name>/model_index.json`) is that folder.
  if (paths.includes('model_index.json')) {
    return { kind: 'diffusers', selected: dropNonSafetensorsDuplicates(paths) }
  }
  const [pipeline] = pipelineRoots(paths)
  if (pipeline) return { kind: 'diffusers', selected: dropNonSafetensorsDuplicates(paths.filter((path) => path.startsWith(pipeline))) }

  // 4b. Bundled audio/TTS folder repo (e.g. Qwen3-TTS: root config.json + model.safetensors + speech_tokenizer/
  //     or standalone speech tokenizer): keep the whole loadable folder together so the runtime loads it offline.
  if (isBundledAudioFolder(paths)) {
    return { kind: 'folder', selected: bundledFolderFiles(paths) }
  }

  // 5. Last-resort fallback: a root `.safetensors` file excluded from step 3 as a likely diffusers
  //    component duplicate, but with no `model_index.json` to confirm that and no alternative root
  //    file to prefer instead — rescue it rather than select nothing.
  const rootSafetensors = entries.filter((e) => !e.path.includes('/') && e.path.toLowerCase().endsWith('.safetensors'))
  if (rootSafetensors.length > 0) return { kind: 'single', selected: [pickLargest(rootSafetensors)] }

  return { kind: 'none', selected: [] }
}
