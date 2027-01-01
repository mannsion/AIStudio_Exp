import { posix, win32 } from 'node:path'

export type HostPathAnchor = { native: string; daemon: string }

/** Translate only paths covered by observed mount pairs; never infer Docker Desktop drive locations. */
export function daemonLibraryPath(input: string, anchors: readonly HostPathAnchor[]): string {
  const value = input.trim()
  if (!value || /[\u0000-\u001f\u007f]/.test(value)) throw new Error('Choose an absolute model library directory.')
  const windows = /^[A-Za-z]:[\\/]/.test(value) || value.startsWith('\\\\')
  const path = windows ? win32 : posix
  if (!path.isAbsolute(value)) throw new Error('Choose an absolute model library directory.')
  for (const anchor of [...anchors].sort((left, right) => right.native.length - left.native.length)) {
    const anchorWindows = /^[A-Za-z]:[\\/]/.test(anchor.native) || anchor.native.startsWith('\\\\')
    if (windows !== anchorWindows) continue
    const relative = path.relative(anchor.native, value)
    if (relative === '') return anchor.daemon
    if (!path.isAbsolute(relative) && relative !== '..' && !relative.startsWith(`..${path.sep}`)) return `${anchor.daemon.replace(/\/$/, '')}/${relative.split(path.sep).join('/')}`
  }
  if (windows) throw new Error('This Windows path is outside the verified Docker mounts. Configure its host mount through the launcher, or supply a verified Docker-daemon path.')
  return posix.normalize(value)
}

export function sameDaemonPath(left: string, right: string): boolean { return left.replace(/\/+$/, '') === right.replace(/\/+$/, '') }
