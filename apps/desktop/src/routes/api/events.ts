import { createFileRoute } from '@tanstack/react-router'

/** One Server-Sent Events stream per browser tab; see `~/lib/events/contract.ts` for why SSE, not WS. */
export const Route = createFileRoute('/api/events')({
  server: { handlers: {
    GET: async ({ request }) => (await import('~/server/events/sse')).handleEventStream(request),
  } },
})
