import { createFileRoute } from '@tanstack/react-router'

/** Conductor's tool provider RPC for agent turns; authenticated by the turn's capability token (src/server/agents/provider.ts). */
export const Route = createFileRoute('/api/internal/agents')({
  server: { handlers: {
    POST: async ({ request }) => {
      const [{ toolProviderResponse }, { agentToolProvider }] = await Promise.all([import('~/server/agents/provider'), import('~/server/agents/sessions')])
      return toolProviderResponse(request, agentToolProvider)
    },
  } },
})
