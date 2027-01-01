import { useSelector } from '@tanstack/react-store'
import { Store } from '@tanstack/store'

type SettingsDraft = { source: string; baseline: string }

const drafts = new Store<Record<string, SettingsDraft>>({})

export function getSettingsDraft(key: string) {
  return drafts.state[key]
}

export function useSettingsDraft(key: string) {
  return useSelector(drafts, (state) => state[key])
}

export function keepSettingsDraft(key: string, source: string, baseline: string) {
  if (source === baseline) clearSettingsDraft(key)
  else drafts.setState((state) => ({ ...state, [key]: { source, baseline } }))
}

export function clearSettingsDraft(key: string) {
  drafts.setState((state) => Object.fromEntries(Object.entries(state).filter(([id]) => id !== key)))
}

/** Called when the global settings are reset so stale drafts do not remain in the UI. */
export function clearSettingsDrafts(scope?: 'global' | 'workspace', storeId?: string) {
  const prefix = scope === 'workspace' && storeId ? `${scope}:${storeId}:` : `${scope}:`
  drafts.setState((state) => scope ? Object.fromEntries(Object.entries(state).filter(([id]) => !id.startsWith(prefix))) : {})
}
