import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import type { AppPolicies } from './schema'
import { APP_SCOPE } from '~/lib/query-scope'

export const getPolicies = createServerFn({ method: 'GET' }).handler(async (): Promise<AppPolicies> => {
  const { readPolicies } = await import('~/server/policies/store')
  return readPolicies()
})

export const policiesQuery = queryOptions({ queryKey: ['policies'], meta: { ...APP_SCOPE, reads: [resources.settings('global', 'app/policies')] }, queryFn: () => getPolicies() })
