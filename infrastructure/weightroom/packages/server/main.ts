import { parseArgs } from 'node:util'
import { processHome } from './src/home.ts'
import { createServer } from './src/server.ts'

/**
 * The weightroom service: `bun run server` (or the Docker image).
 * Options: --home (else WEIGHTROOM_HOME, else the OS cache dir), WEIGHTROOM_BIND
 * (default 127.0.0.1), WEIGHTROOM_PORT (default 8793). Keys: HF_TOKEN, CIVITAI_API_KEY.
 */
if (import.meta.main) {
  const { values: args } = parseArgs({
    args: process.argv.slice(2),
    options: { home: { type: 'string' }, bind: { type: 'string' }, port: { type: 'string' } },
    strict: false,
  })
  const home = processHome(typeof args.home === 'string' ? args.home : undefined)
  const hostname = (typeof args.bind === 'string' ? args.bind : '') || process.env.WEIGHTROOM_BIND || '127.0.0.1'
  const port = Number((typeof args.port === 'string' ? args.port : '') || process.env.WEIGHTROOM_PORT || 8793)
  const server = await createServer({ home })
  const http = Bun.serve({ hostname, port, idleTimeout: 0, fetch: server.app.fetch })
  console.log(`[weightroom] ${hostname}:${port} · home ${home}`)
  for (const signal of ['SIGINT', 'SIGTERM'] as const) {
    process.on(signal, () => {
      server.close()
      void http.stop(true).then(() => process.exit(0))
    })
  }
}
