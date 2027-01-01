import type { SettingsDocument, SettingsDocumentKind, SettingsJson, SettingsValue } from './types'
import { desktopBootstrap } from '../policies/bootstrap'

export const SETTINGS_SCHEMA = 'aistudio.settings/v1'
export const MAX_SETTINGS_DOCUMENT_BYTES = desktopBootstrap.settings.documentBytes
export const MAX_SETTINGS_DOCUMENTS = desktopBootstrap.settings.documents
export const MAX_SETTINGS_TOTAL_BYTES = desktopBootstrap.settings.totalBytes

export function isSettingsId(id: string): boolean {
  return /^(?:app|workspace|agents)\/[a-z0-9][a-z0-9-]*(?:\/[a-z0-9][a-z0-9-]*)*$/.test(id)
}

export function isWorkspaceSettingsId(id: string): boolean {
  return isSettingsId(id) && (id.startsWith('workspace/') || id.startsWith('agents/'))
}

export function settingsDocumentPath(id: string, kind: SettingsDocumentKind): string {
  if (!isSettingsId(id)) throw new Error('Invalid settings document id.')
  if ((id.startsWith('agents/')) !== (kind === 'markdown')) throw new Error('Agent settings use Markdown; other settings use JSON.')
  return `${id}.${kind === 'json' ? 'json' : 'md'}`
}

export function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false
  const prototype = Object.getPrototypeOf(value)
  return prototype === Object.prototype || prototype === null
}

function canonicalJson(value: unknown): SettingsJson {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (Array.isArray(value)) return value.map(canonicalJson)
  if (isPlainRecord(value)) return Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalJson(value[key])]))
  throw new Error('Settings values must contain only JSON data.')
}

export function canonicalSettingsJson(value: unknown): string {
  return JSON.stringify(canonicalJson(value))
}

function validateVersion(version: unknown): asserts version is number {
  if (!Number.isSafeInteger(version) || (version as number) < 1) throw new Error('A settings version must be a positive integer.')
}

export function encodeSettingsDocument(document: { id: string; kind: SettingsDocumentKind; version: number; value: unknown }): string {
  settingsDocumentPath(document.id, document.kind)
  validateVersion(document.version)
  let source: string
  if (document.kind === 'json') {
    if (!isPlainRecord(document.value)) throw new Error('JSON settings require an object value.')
    source = `${JSON.stringify({ $schema: SETTINGS_SCHEMA, id: document.id, version: document.version, value: canonicalJson(document.value) }, null, 2)}\n`
  } else {
    if (typeof document.value !== 'string') throw new Error('Markdown settings require text.')
    const body = document.value.replace(/\r\n?/g, '\n').replace(/\n*$/, '')
    source = `<!-- aistudio-settings: ${JSON.stringify({ format: 1, id: document.id, version: document.version })} -->\n${body}\n`
  }
  if (new TextEncoder().encode(source).byteLength > MAX_SETTINGS_DOCUMENT_BYTES) throw new Error('Settings document exceeds the size limit.')
  return source
}

export function decodeSettingsDocument(path: string, source: string): SettingsDocument {
  if (typeof source !== 'string' || new TextEncoder().encode(source).byteLength > MAX_SETTINGS_DOCUMENT_BYTES) throw new Error('Settings document exceeds the size limit.')
  const kind: SettingsDocumentKind = path.endsWith('.json') ? 'json' : path.endsWith('.md') ? 'markdown' : (() => { throw new Error('Unsupported settings document extension.') })()
  const id = path.slice(0, kind === 'json' ? -5 : -3)
  if (settingsDocumentPath(id, kind) !== path) throw new Error('Invalid settings document path.')
  let version: number
  let value: SettingsValue
  if (kind === 'json') {
    const parsed: unknown = JSON.parse(source)
    if (!isPlainRecord(parsed) || Object.keys(parsed).sort().join() !== '$schema,id,value,version' || parsed.$schema !== SETTINGS_SCHEMA || parsed.id !== id) {
      throw new Error('The JSON settings header must match its document path and supported schema.')
    }
    validateVersion(parsed.version)
    if (!isPlainRecord(parsed.value)) throw new Error('JSON settings require an object value.')
    version = parsed.version
    value = canonicalJson(parsed.value) as Record<string, SettingsJson>
  } else {
    const normalized = source.replace(/\r\n?/g, '\n')
    const newline = normalized.indexOf('\n')
    const first = newline < 0 ? normalized : normalized.slice(0, newline)
    const header = /^<!-- aistudio-settings: (\{.*\}) -->$/.exec(first)
    if (!header) throw new Error('Markdown settings require their version header on the first line.')
    const parsed: unknown = JSON.parse(header[1])
    if (!isPlainRecord(parsed) || Object.keys(parsed).sort().join() !== 'format,id,version' || parsed.format !== 1 || parsed.id !== id) {
      throw new Error('The Markdown settings header must match its document path and supported format.')
    }
    validateVersion(parsed.version)
    version = parsed.version
    value = newline < 0 ? '' : normalized.slice(newline + 1)
  }
  const document = { id, path, kind, version, value, source: '' }
  document.source = encodeSettingsDocument(document)
  if (kind === 'markdown') document.value = document.source.slice(document.source.indexOf('\n') + 1)
  return document
}
