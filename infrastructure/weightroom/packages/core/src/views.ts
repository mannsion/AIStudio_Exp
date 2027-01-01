/**
 * Default placement for a newly downloaded file (docs/design.md §5: "Files are placed by the
 * layout profile from the record's kind and family"). `familyDirs` (from `WeightroomConfig`) lets
 * a host override any of these; when it doesn't, the family-subfolder default below tries to match
 * the user's real `/data/aimodels` layout rather than a generic lineage path — several real
 * folders are flat (`flux1.d`, `chroma`, `qwen-2.1`, `qwen-edit`, `wan`) even though their family
 * has a parent, so those are explicit overrides; everything else falls back to the lineage joined
 * root-to-leaf (`sdxl/illustrious`, which happens to match the real folder with no override needed).
 *
 * `krea2` is deliberately **not** nested under `sdxl` here, even though the user's existing files
 * happen to sit in `checkpoints/sdxl/krea2/` — see the note in `families.ts`: real tensor evidence
 * shows Krea 2 is its own architecture, not an SDXL variant, so a *new* Krea 2 download defaults to
 * `checkpoints/krea2/`. The old folder is just the user's historical filing choice; identification
 * (`scan`) reads existing files where they are regardless, per docs/design.md §5.
 */

import type { Kind, ViewLink } from './types.ts'
import { comfyFolderFor } from './kinds.ts'
import { familyLineage } from './families.ts'

const FAMILY_DIR_OVERRIDE: Record<string, string> = {
  'flux1-dev': 'flux1.d',
  'chroma': 'chroma',
  'qwen-image-2.1': 'qwen-2.1',
  'qwen-image-edit': 'qwen-edit',
  'qwen-image-edit-2509': 'qwen-edit',
  'qwen-image-edit-2511': 'qwen-edit',
  'minimax-h3-audio': 'minimax-h3',
  'wan2.1': 'wan',
  'wan2.2': 'wan',
  // Z-Image's children share its folder, as Wan's do; Pony V7 files go to `ponyv7/`, not under the AuraFlow lineage
  'z-image-turbo': 'z-image',
  'z-image-base': 'z-image',
  'pony-v7': 'ponyv7',
  'qwen3-tts-design': 'qwen3-tts',
  'qwen3-tts-custom': 'qwen3-tts',
  'qwen3-tts-base': 'qwen3-tts',
  'ming-image-0.2': 'ming-image',
  'ming-image-0.2-layer': 'ming-image',
  'sensenova-u1.6': 'sensenova-u1',
}

/** Kinds the library browses by family subfolder; the rest (text encoders, clip-vision, upscalers, …) sit flat. */
const FAMILY_SUBFOLDER_KINDS = new Set<Kind>(['checkpoint', 'diffusion-model', 'lora', 'vae', 'controlnet', 'embedding', 'tts'])

function defaultFamilyDir(family: string): string {
  const override = FAMILY_DIR_OVERRIDE[family]
  if (override) return override
  const lineage = familyLineage(family) // self first, then ancestors
  return [...lineage].reverse().join('/') // root..self
}

export function defaultViewLink(
  input: { kind: Kind; family: string | null; fileName: string; familyDirs?: Record<string, string> },
): ViewLink {
  const { kind, family, fileName, familyDirs } = input

  // a projector (mmproj) is loaded beside its LLM by the same server, so it shares the LLM view and family folder
  if (kind === 'llm' || kind === 'llm-projector') {
    return { view: 'llm', folder: family ?? 'other', name: fileName }
  }

  const folder = comfyFolderFor(kind)
  if (!folder) {
    return { view: 'comfyui', folder: 'other', name: fileName }
  }

  if (!FAMILY_SUBFOLDER_KINDS.has(kind) || !family) {
    return { view: 'comfyui', folder, name: fileName }
  }

  const dir = familyDirs?.[family] ?? defaultFamilyDir(family)
  return { view: 'comfyui', folder, name: `${dir}/${fileName}` }
}
