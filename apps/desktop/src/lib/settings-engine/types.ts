export type SettingsScope = 'global' | 'workspace'
export type SettingsDocumentKind = 'json' | 'markdown'
export type SettingsJson = null | boolean | number | string | SettingsJson[] | { [key: string]: SettingsJson }
export type SettingsValue = Record<string, SettingsJson> | string

export type SettingsDocument = {
  id: string
  path: string
  kind: SettingsDocumentKind
  version: number
  /** Complete encoded source, including its version header. */
  source: string
  /** JSON object's value, or the Markdown body without its version header. */
  value: SettingsValue
}

export type SettingsConflictValue = { exists: boolean; value?: SettingsJson }
export type SettingsConflict = {
  /** JSON pointer, Markdown section key, or '' for the whole source. */
  path: string
  kind: 'value' | 'source-version'
  baseline: SettingsConflictValue
  current: SettingsConflictValue
  incoming: SettingsConflictValue
}

export type SettingsDetail = SettingsDocument & {
  scope: SettingsScope
  inherited: boolean
  /** Immediate parent's complete source: disk defaults or effective global settings. */
  defaultSource: string
  conflicts: SettingsConflict[]
}

export type SettingsEngine = {
  initialize(): Promise<void>
  synchronizeGlobal(): Promise<void>
  list(scope: SettingsScope): Promise<SettingsDetail[]>
  /** One coherent resolved tree for runtime consumers, including global-only documents. */
  snapshot(scope: SettingsScope): Promise<SettingsDocument[]>
  read(scope: SettingsScope, id: string): Promise<SettingsDetail>
  /** Source editors provide the exact effective source their draft was based on. */
  save(scope: SettingsScope, id: string, source: string, expectedSource?: string): Promise<SettingsDetail>
  update(scope: SettingsScope, id: string, mutate: (value: SettingsValue, detail: SettingsDetail, documents: readonly SettingsDocument[]) => unknown | Promise<unknown>): Promise<SettingsDetail>
  reset(scope: SettingsScope, id: string): Promise<SettingsDetail | null>
  restore(scope: SettingsScope): Promise<SettingsDetail[]>
  resolve(scope: SettingsScope, id: string, choice: 'current' | 'incoming'): Promise<SettingsDetail | null>
  export(scope: SettingsScope): Promise<Record<string, string>>
  promoteWorkspace(ids?: string[]): Promise<SettingsDetail[]>
  applyGlobalToWorkspaces(ids?: string[]): Promise<void>
  invalidate(storeKey?: string): void
}
