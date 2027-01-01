/** Complete versioned settings tree, matching defaultSettings on disk. */
export const SETTINGS_ARCHIVE = 'aistudio-settings.zip'

export const SETTINGS_EXPORT_ERRORS = {
  locked: 'The workspace was closed or locked. Open it and try exporting again.',
  unavailable: 'Storage is unavailable. Reconnect its drive and try exporting again.',
  invalid: 'The export request is invalid. Reload Workspace settings and try again.',
  failed: 'Settings could not be exported. Try again.',
} as const

export type SettingsExportErrorCode = keyof typeof SETTINGS_EXPORT_ERRORS

export function isSettingsExportErrorCode(value: unknown): value is SettingsExportErrorCode {
  return typeof value === 'string' && Object.hasOwn(SETTINGS_EXPORT_ERRORS, value)
}
