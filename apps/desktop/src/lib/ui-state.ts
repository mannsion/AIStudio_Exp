import { resources } from '~/lib/events/resources'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { ThemeMode } from '~/lib/theme'
import { queryOptions } from '@tanstack/react-query'
import type { AppPolicies } from './policies/schema'

export type UiState = {
  theme?: ThemeMode
  dock?: {
    left?: { open: boolean; width: number }
    right?: { open: boolean; width: number }
    /** Each view's own side panel, by owner. */
    views?: Record<string, { open: boolean; width: number }>
    bottom?: {
      open: boolean
      height: number
      scope: 'all' | 'center'
      maximized: boolean
    }
  }
  /** View choices screens keep (src/store/app-store.ts `remember`). */
  remembered?: Record<string, string>
}

// docks have a minimum (they never collapse to nothing) and no maximum: the user sizes them as far as the window allows
const atLeast = (min: number) => v.pipe(v.number(), v.finite(), v.minValue(min))
export function createUiPreferencesSchema(policies: AppPolicies) {
const side = v.object({ open: v.boolean(), width: atLeast(policies.ui.dock.sideMin) })
return v.strictObject({
  theme: v.picklist(['light', 'dark', 'system']),
  dock: v.object({
    left: side, right: side,
    views: v.optional(v.pipe(v.record(v.pipe(v.string(), v.minLength(1), v.maxLength(policies.ui.viewPanels.idChars)), side), v.check((value) => Object.keys(value).length <= policies.ui.viewPanels.count, 'Too many view panels.'))),
    bottom: v.object({ open: v.boolean(), height: atLeast(policies.ui.dock.bottomMin), scope: v.picklist(['all', 'center']), maximized: v.boolean() }),
  }),
})
}
export const createUiSchema = (policies: AppPolicies) => v.strictObject({
  ...v.partial(createUiPreferencesSchema(policies)).entries,
  // any number of choices: each is bounded in size, the whole file by the bootstrap's `state.rememberedBytes`
  remembered: v.optional(
    v.record(v.pipe(v.string(), v.minLength(1), v.maxLength(policies.ui.remembered.keyChars)), v.pipe(v.string(), v.maxLength(policies.ui.remembered.valueChars))),
  ),
})

export const getUiState = createServerFn({ method: 'GET' }).handler(
  async (): Promise<UiState> => {
    const { readUiState } = await import('~/server/settings-engine/ui-state')
    return readUiState()
  },
)

export const saveUiState = createServerFn({ method: 'POST' })
  .validator(async (data: { state: UiState; baseline: UiState }) => {
    const { readPolicies } = await import('~/server/policies/store')
    const schema = createUiSchema(await readPolicies())
    return v.parse(v.strictObject({ state: schema, baseline: schema }), data)
  })
  .handler(async ({ data }): Promise<UiState> => {
    const { writeUiState } = await import('~/server/settings-engine/ui-state')
    return writeUiState(data.state, data.baseline)
  })

export const uiStateQuery = queryOptions({ queryKey: ['ui-state'], meta: { reads: [resources.settings('global', 'app/ui')] }, queryFn: () => getUiState() })
