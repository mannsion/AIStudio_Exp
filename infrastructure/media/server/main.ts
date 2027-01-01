import { mkdir } from 'node:fs/promises'
import { createHandler } from './handler.ts'
import { loadConfig } from './config.ts'
import { JobManager } from './jobs.ts'

export function createMediaServer(config = loadConfig(), overrides: { port?: number; graceMs?: number } = {}) {
  const manager = new JobManager({
    scratchDir: config.scratchDir,
    ffmpeg: config.ffmpeg,
    ffprobe: config.ffprobe,
    rhubarb: config.rhubarb,
    parallel: config.parallel,
    fontFile: config.fontFile,
    retentionMs: config.retentionMs,
    graceMs: overrides.graceMs,
  })
  const server = Bun.serve({
    port: overrides.port ?? config.port,
    hostname: config.bind,
    idleTimeout: 0,
    fetch: createHandler(manager, config.ffmpeg),
  })
  return { server, manager }
}

if (import.meta.main) {
  const config = loadConfig()
  await mkdir(config.scratchDir, { recursive: true })
  createMediaServer(config)
  console.log(`media service on ${config.bind}:${config.port}, scratch ${config.scratchDir}, ${config.parallel} parallel`)
}
