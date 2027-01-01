/**
 * A service configuration field as the startup catalog declares it (infrastructure/configuration/bootstrap/startup.json).
 * Its saved value is one string in the service connection and reaches the container as the field's environment variable.
 *
 * - `model-file`: a relative path in the service's Weightroom model view.
 * - `directory`: an absolute host directory (translated into mounts, not passed through verbatim).
 * - `text`: free text.
 * - `options`: any subset of the declared options, saved as their ids separated by single spaces in catalog order
 *   (empty: none). Option ids are restricted to `[a-z0-9_]`, so a launcher can word-split the value safely.
 */
export type ConfigurationOption = { id: string; label: string; detail: string }
type Field = { label: string; kind: string; extensions: readonly string[]; options?: readonly ConfigurationOption[] }

export const CONFIGURATION_OPTION_ID = /^[a-z0-9][a-z0-9_]*$/

export function selectedOptions(value: string): string[] {
  return value ? value.split(' ') : []
}

/** The saved value of an options field selecting `selected`: its ids in catalog order, whatever order they were picked in. */
export function formatOptions(field: Field, selected: Iterable<string>): string {
  const chosen = new Set(selected)
  return (field.options ?? []).filter((option) => chosen.has(option.id)).map((option) => option.id).join(' ')
}

/** Why `value` is invalid for `field`, or null. The one validation the app (on save) and Conductor (on start) share. */
export function configurationProblem(field: Field, value: string, maxChars: number): string | null {
  if (value.length > maxChars || /[\u0000-\u001f\u007f]/.test(value)) return `${field.label} is invalid.`
  if (!value) return null
  if (field.kind === 'model-file' && (value.startsWith('/') || value.includes('\\') || value.split('/').some((part) => !part || part === '.' || part === '..') || !field.extensions.some((extension) => value.toLowerCase().endsWith(extension)))) return `${field.label} must be a relative model view path.`
  if (field.kind === 'directory' && !value.startsWith('/') && !/^[A-Za-z]:[\\/]/.test(value) && !/^\\\\[^\\]+\\[^\\]+/.test(value)) return `${field.label} must be an absolute host directory.`
  if (field.kind === 'options' && formatOptions(field, selectedOptions(value)) !== value) return `${field.label} lists an unknown or repeated option.`
  return null
}

/**
 * Whether a field's saved value reaches its container verbatim (as its environment variable), so a running container
 * can be compared with the saved configuration. A directory becomes mounts instead; those are compared through the
 * model library.
 */
export function reachesContainer(field: { kind: string }): boolean {
  return field.kind !== 'directory'
}

/**
 * Whether a field is part of setup evidence. Options tune how a set-up service runs (ComfyUI's optimizations); changing
 * them restarts the service but never makes a completed setup incomplete.
 */
export function isSetupEvidence(field: { kind: string }): boolean {
  return field.kind !== 'options'
}
