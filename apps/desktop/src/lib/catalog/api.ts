import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import type { AppCatalog } from './schema'
import { APP_SCOPE } from '~/lib/query-scope'

export const getCatalog = createServerFn({ method: 'GET' }).handler(async (): Promise<AppCatalog> => (await import('~/server/catalog/store')).readCatalog())
export const catalogQuery = queryOptions({ queryKey: ['app-catalog'], meta: { ...APP_SCOPE, reads: [resources.settings('global', 'app/catalog'), resources.settings('global', 'app/plugins')] }, queryFn: () => getCatalog() })
