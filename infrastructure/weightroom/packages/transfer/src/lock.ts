import { dlopen, FFIType, suffix } from 'bun:ffi'
import { open, stat } from 'node:fs/promises'
import { removeQuiet } from './state.ts'

/**
 * An exclusive lock so two writers never write the same partial. The lock is an OS file lock (`flock`) on the lock file,
 * so it ends with the process that holds it: a lock file left by a process that died (a container restart mid-download)
 * no longer blocks the destination.
 */
export class LockHeld extends Error {
  constructor(public readonly lockPath: string) {
    super(`transfer locked: another process is writing this destination (${lockPath})`)
    this.name = 'LockHeld'
  }
}

const LOCK_EX_NB = 2 | 4 // LOCK_EX | LOCK_NB on Linux and macOS

let flockFn: ((fd: number, operation: number) => number) | null | undefined
function getFlock(): ((fd: number, operation: number) => number) | null {
  if (flockFn !== undefined) return flockFn
  const candidates = process.platform === 'darwin'
    ? [`libSystem.${suffix}`]
    : [`libc.${suffix}.6`, 'libc.musl-x86_64.so.1', 'libc.musl-aarch64.so.1']
  for (const name of candidates) {
    try {
      const lib = dlopen(name, { flock: { args: [FFIType.i32, FFIType.i32], returns: FFIType.i32 } })
      flockFn = lib.symbols.flock
      return flockFn
    } catch { /* try next */ }
  }
  flockFn = null
  return null
}

const inProcessLocks = new Set<string>()

export async function withLock<T>(lockPath: string, fn: () => Promise<T>): Promise<T> {
  const flock = getFlock()
  if (!flock) {
    if (inProcessLocks.has(lockPath)) throw new LockHeld(lockPath)
    inProcessLocks.add(lockPath)
    try {
      return await fn()
    } finally {
      inProcessLocks.delete(lockPath)
      await removeQuiet(lockPath)
    }
  }
  const file = await open(lockPath, 'a+')
  let held = false
  try {
    held = flock(file.fd, LOCK_EX_NB) === 0
    // A holder that finished removed the file it locked; locking that removed file proves nothing.
    if (held && (await file.stat()).ino !== (await stat(lockPath).catch(() => null))?.ino) held = false
  } catch (err) {
    await file.close().catch(() => {})
    throw err
  }
  if (!held) {
    await file.close().catch(() => {})
    throw new LockHeld(lockPath)
  }
  try {
    await file.truncate(0)
    await file.write(new TextEncoder().encode(`${process.pid}\n${new Date().toISOString()}\n`), 0, undefined, 0)
  } catch {
    // best effort; the OS lock is what matters
  }
  try {
    return await fn()
  } finally {
    // Removed while still locked, so no other writer can lock this file in between.
    await removeQuiet(lockPath)
    await file.close().catch(() => {})
  }
}
