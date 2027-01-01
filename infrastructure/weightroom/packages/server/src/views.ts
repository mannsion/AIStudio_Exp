import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import type { LibraryApi } from '../../core/src/ports.ts'
import type { ViewStatus } from './contract.ts'

/**
 * The consumer views (ComfyUI, LLM servers) as the API reports them, with a
 * ready-to-paste ComfyUI `extra_model_paths.yaml` section. `comfyBase` is the
 * path the ComfyUI process sees for this weightroom home (in a container the
 * home is mounted there; with symlink views the whole home must be mounted,
 * because the links point into `store/`).
 */
export async function viewStatus(library: LibraryApi, comfyBase: string): Promise<ViewStatus[]> {
  const result: ViewStatus[] = []
  for (const [view, settings] of Object.entries(library.config.views) as [ViewStatus['view'], { mode: 'symlink' | 'hardlink' }][]) {
    const path = join(library.home, 'views', view)
    const folders: string[] = []
    let entries = 0
    try {
      for (const folder of await readdir(path, { withFileTypes: true })) {
        if (!folder.isDirectory()) continue
        folders.push(folder.name)
        entries += await countEntries(join(path, folder.name))
      }
    } catch {
      // the view has not been built yet
    }
    folders.sort()
    result.push({
      view, path, mode: settings.mode, entries,
      ...(view === 'comfyui' ? { comfyExtraModelPaths: comfySnippet(`${comfyBase.replace(/\/+$/, '')}/views/comfyui`, folders, settings.mode) } : {}),
    })
  }
  return result
}

async function countEntries(dir: string): Promise<number> {
  let count = 0
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (entry.isDirectory() && !entry.isSymbolicLink()) count += await countEntries(join(dir, entry.name))
    else count++
  }
  return count
}

/** ComfyUI folder names that also go by another name in ComfyUI itself. */
const ALSO: Record<string, string[]> = { diffusion_models: ['unet'], text_encoders: ['clip'] }

function comfySnippet(basePath: string, folders: string[], mode: 'symlink' | 'hardlink'): string {
  const names = folders.length ? folders : ['checkpoints', 'diffusion_models', 'loras', 'vae', 'text_encoders', 'clip_vision', 'controlnet', 'embeddings', 'upscale_models']
  const lines = [
    '# ComfyUI extra_model_paths.yaml — models managed by weightroom',
    mode === 'symlink'
      ? '# Symlink view: mount the whole weightroom home (not just views/) so the links into store/ resolve.'
      : '# Hard-link view: mounting views/comfyui alone is enough.',
    'weightroom:',
    `  base_path: ${basePath}`,
  ]
  for (const name of names) {
    lines.push(`  ${name}: ${name}`)
    for (const alias of ALSO[name] ?? []) lines.push(`  ${alias}: ${name}`)
  }
  return lines.join('\n')
}
