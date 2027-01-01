import { createFileRoute } from '@tanstack/react-router'

/** Server readiness only; no settings or workspace data is loaded by the bootstrap probe. */
export const Route = createFileRoute('/health')({
  server: { handlers: { GET: () => Response.json({ ok: true }, { headers: { 'cache-control': 'no-store' } }) } },
})
