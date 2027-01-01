import { CANCEL_GRACE_MS, STDERR_LINES } from '../ffmpeg/run.ts'

export type RhubarbResult = { code: number; stdout: string; stderr: string }
export type RhubarbHandle = { cancel: () => void; done: Promise<RhubarbResult> }

/** Runs `rhubarb` (a path, or a path plus leading arguments) with `args`; stdout whole, stderr's last lines. Cancel: SIGTERM, then SIGKILL after the grace. */
export function startRhubarb(bin: string[], args: string[], options: { graceMs?: number } = {}): RhubarbHandle {
  const [cmd, ...lead] = bin
  const child = Bun.spawn([cmd, ...lead, ...args], { stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  let killTimer: ReturnType<typeof setTimeout> | undefined
  const done = (async () => {
    const [stdout, stderrRaw, code] = await Promise.all([
      new Response(child.stdout).text(),
      new Response(child.stderr).text(),
      child.exited,
    ])
    clearTimeout(killTimer)
    const stderr = stderrRaw.split(/\r?\n/).filter((line) => line.trim()).slice(-STDERR_LINES).join('\n')
    return { code, stdout, stderr }
  })()
  return {
    done,
    cancel() {
      try {
        child.kill('SIGTERM')
      } catch { /* already exited */ }
      killTimer = setTimeout(() => {
        try {
          child.kill('SIGKILL')
        } catch { /* already exited */ }
      }, options.graceMs ?? CANCEL_GRACE_MS)
    },
  }
}
