import type { Resolution } from '../../core/src/types.ts'

/**
 * A tiny glob for `exclude` patterns: `*` matches one path segment, `**` matches across
 * segments (e.g. `*​/unet/diffusion_pytorch_model.bin`, `**​/*.bin`). No brace/char-class support —
 * manifests name exact shard files, not arbitrary patterns.
 */
function globToRegExp(glob: string): RegExp {
  const escaped = glob.replace(/[.+^${}()|[\]\\]/g, '\\$&')
  const pattern = escaped.replace(/\*\*/g, '\u0000').replace(/\*/g, '[^/]*').replace(/\u0000/g, '.*')
  return new RegExp(`^${pattern}$`)
}

function matchesAny(path: string, globs: string[]): boolean {
  return globs.some((glob) => globToRegExp(glob).test(path))
}

/**
 * Turns a manifest/API file selection into the exact paths `library.install` should fetch: an
 * entry ending in `/` means "every file under this repo folder" (expanded against the resolved
 * revision's file list); `exclude` globs are applied after expansion. Returns `undefined` when
 * neither `files` nor `exclude` is given, so the caller falls back to the resolution's own
 * default selection unchanged.
 */
export function resolveFileSelection(
  resolution: Pick<Resolution, 'files' | 'selected'>,
  files?: string[],
  exclude?: string[],
): string[] | undefined {
  if (files === undefined && !exclude?.length) return undefined
  const allPaths = resolution.files.map((f) => f.path)
  let selected: string[]
  if (files === undefined) {
    selected = [...resolution.selected]
  } else {
    const picked = new Set<string>()
    for (const pattern of files) {
      if (pattern.endsWith('/')) {
        for (const path of allPaths) if (path.startsWith(pattern)) picked.add(path)
      } else if (allPaths.includes(pattern)) {
        picked.add(pattern)
      }
    }
    selected = [...picked]
  }
  return exclude?.length ? selected.filter((path) => !matchesAny(path, exclude)) : selected
}
