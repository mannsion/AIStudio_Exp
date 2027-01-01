import { lstat, readdir } from 'node:fs/promises'
import type { MeasureFs } from '../../lib/disk-use/measure'

/**
 * The real file system for the walk: allocated blocks as the system reports them (`blocks * 512`, as `du` counts), the
 * `dev:ino` identity for hard links. `real` maps a host path to the path the process reads (a container's mount of the host).
 * Where the system gives no block count (Windows), the length rounded up to 4 KiB stands in.
 */
export function createRealFs(real: (hostPath: string) => string = (path) => path): MeasureFs {
  return {
    async stat(path) {
      const info = await lstat(real(path), { bigint: true })
      const directory = info.isDirectory()
      const blocks = (info as { blocks?: bigint }).blocks
      const bytes = blocks !== undefined && blocks !== null ? Number(blocks) * 512 : Math.ceil(Number(info.size) / 4096) * 4096
      return { id: `${info.dev}:${info.ino}`, bytes, directory, linked: !directory && info.nlink > 1n }
    },
    list: (path) => readdir(real(path)),
  }
}
