import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '../events/resources'
import { APP_SCOPE } from '../query-scope'
import type { AgentModelStatus } from '../agents/types'

/** Whether a provider and model can serve the picture judge (Settings › Plugins › Image › Picture judge): the model's status, `images` says whether it takes pictures. */
export const getJudgeModelStatus = createServerFn({ method: 'POST' })
  .validator((value: { provider: string; model: string }) => v.parse(v.strictObject({ provider: v.pipe(v.string(), v.minLength(1), v.maxLength(200)), model: v.pipe(v.string(), v.minLength(1), v.maxLength(400)) }), value))
  .handler(async ({ data }): Promise<AgentModelStatus> => {
    const { agentModelStatus } = await import('~/server/agents/model')
    return agentModelStatus(data, 'picture judge')
  })

export const judgeModelQuery = (provider: string, model: string) => queryOptions({
  queryKey: ['judge-model', provider, model],
  queryFn: () => getJudgeModelStatus({ data: { provider, model } }),
  meta: { ...APP_SCOPE, reads: [resources.settings('global', 'app/settings'), resources.settings('global', 'app/catalog'), resources.services] },
})
