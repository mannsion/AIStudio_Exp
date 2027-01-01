import { createFileRoute } from '@tanstack/react-router'

export const Route = createFileRoute('/api/internal/setup')({
  server: { handlers: {
    GET: async ({ request }) => (await import('~/server/setup/repository')).setupRepositoryResponse(request),
    POST: async ({ request }) => (await import('~/server/setup/repository')).setupRepositoryResponse(request),
  } },
})
