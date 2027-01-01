import * as v from 'valibot'
import { createUiPreferencesSchema, createUiSchema, type UiState } from '../../lib/ui-state'
import { policiesFromDocuments } from '../../lib/policies/schema'
import { desktopBootstrap } from '../../lib/policies/bootstrap'
import { mergeRememberedChanges, mergeSettingsChanges } from '../../lib/settings-engine/changes'
import { globalState, type createGlobalStateStore } from '../global-store/state'
import { settingsEngine, type SettingsEngine } from './service'

export function createUiSettingsStore(engine: Pick<SettingsEngine, 'snapshot' | 'update'>, runtime: Pick<ReturnType<typeof createGlobalStateStore>, 'read' | 'update'>) {
  return {
    async read(): Promise<UiState> {
      const [documents, remembered] = await Promise.all([
        engine.snapshot('global'),
        runtime.read('ui/remembered', {} as Record<string, string>, desktopBootstrap.state.rememberedBytes),
      ])
      const document = documents.find((item) => item.id === 'app/ui')
      if (!document) throw new Error('Interface settings are missing.')
      return v.parse(createUiSchema(policiesFromDocuments(documents)), { ...(document.value as UiState), remembered })
    },
    async write(state: UiState, baseline: UiState): Promise<UiState> {
      let schema!: ReturnType<typeof createUiSchema>
      let remembered: Record<string, string> | undefined
      let originalRemembered: Record<string, string> | undefined
      const document = await engine.update('global', 'app/ui', (value, _detail, documents) => {
        const policies = policiesFromDocuments(documents)
        schema = createUiSchema(policies)
        const { remembered: nextMemory, ...preferences } = v.parse(schema, state)
        const { remembered: previousMemory, ...originalPreferences } = v.parse(schema, baseline)
        remembered = nextMemory
        originalRemembered = previousMemory
        const preferencesSchema = createUiPreferencesSchema(policies)
        const current = v.parse(preferencesSchema, value)
        return v.parse(preferencesSchema, mergeSettingsChanges<UiState>(current, originalPreferences, preferences))
      })
      const savedRemembered = remembered === undefined
        ? await runtime.read('ui/remembered', {} as Record<string, string>, desktopBootstrap.state.rememberedBytes)
        : await runtime.update('ui/remembered', {} as Record<string, string>, (current) => {
          const next = mergeRememberedChanges(current, originalRemembered ?? {}, remembered ?? {})
          return v.parse(schema, { remembered: next }).remembered!
        }, desktopBootstrap.state.rememberedBytes)
      return v.parse(schema, { ...(document.value as UiState), remembered: savedRemembered })
    },
  }
}

const store = createUiSettingsStore(settingsEngine, globalState)
export const readUiState = store.read
export const writeUiState = store.write
