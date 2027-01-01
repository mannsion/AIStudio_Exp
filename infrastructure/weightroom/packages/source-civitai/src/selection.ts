import type { RemoteFile } from '../../core/mod.ts'

/**
 * Default pick among a version's files: safetensors and pickle/virus-scan clean first, then the
 * provider's own `primary` flag, then 'pruned' over 'full'. Pickle formats are never selected by
 * default — an explicit choice elsewhere (library/transfer's `allowUnsafe`) is needed for those.
 * Returns the chosen file's path, or `[]` when nothing in the version is safe to select by default.
 */
export function selectCivitaiFiles(files: RemoteFile[]): string[] {
  const safe = files.filter(isSafeByDefault)
  if (safe.length === 0) return []
  const [best] = [...safe].sort(compareCandidates)
  return best ? [best.path] : []
}

function isSafeByDefault(file: RemoteFile): boolean {
  if (file.format === 'pickle') return false
  return scanOk(file.pickleScan) && scanOk(file.virusScan)
}

function scanOk(result: string | undefined): boolean {
  return result == null || result.toLowerCase() === 'success'
}

function compareCandidates(a: RemoteFile, b: RemoteFile): number {
  const formatRank = (f: RemoteFile) => (f.format === 'safetensors' ? 0 : 1)
  if (formatRank(a) !== formatRank(b)) return formatRank(a) - formatRank(b)
  const primaryRank = (f: RemoteFile) => (f.primary ? 0 : 1)
  if (primaryRank(a) !== primaryRank(b)) return primaryRank(a) - primaryRank(b)
  const sizeRank = (f: RemoteFile) => {
    const tag = f.sizeTag?.toLowerCase()
    return tag === 'pruned' ? 0 : tag === 'full' ? 1 : 0.5
  }
  if (sizeRank(a) !== sizeRank(b)) return sizeRank(a) - sizeRank(b)
  return 0
}
