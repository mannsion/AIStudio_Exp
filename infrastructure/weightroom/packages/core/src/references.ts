/**
 * References: parsing anything a user pastes into a pinned source (docs/design.md §4), and
 * printing an AIR (`urn:air:…`) for a resolved Civitai artifact.
 *
 * Accepted forms (see docs/design.md): `civitai:<model>[@<version>]`, Civitai URLs
 * (`/models/<id>` with `?modelVersionId=`, `/model-versions/<id>`,
 * `/api/download/models/<versionId>`, `civitai.com` and `civitai.red`), AIR
 * (`urn:air:<ecosystem>:<type>:civitai:<model>@<version>`), a bare 64-hex SHA-256 (by-hash),
 * `hf:<org>/<repo>[@<rev>][:<path>]`, HF URLs (`/tree/`, `/blob/`, `/resolve/`), a plain
 * `<org>/<repo>` (→ hf), and any other `http(s)` URL (→ a generic `url` reference).
 */

import type { Kind, Reference, SourceId, SourceRef } from './types.ts'
import { familyLineage } from './families.ts'

export class ReferenceParseError extends Error {
  constructor(input: string) {
    super(`Could not parse a model reference from: ${JSON.stringify(input)}`)
    this.name = 'ReferenceParseError'
  }
}

const SHA256_RE = /^[a-f0-9]{64}$/i
const CIVITAI_SHORT_RE = /^civitai:(\d+)(?:@(\d+))?$/i
const AIR_RE = /^urn:air:[^:]+:[^:]+:civitai:(\d+)@(\d+)$/i
const HF_SHORT_RE = /^hf:([^@:]+\/[^@:]+)(?:@([^:]+))?(?::(.+))?$/i
const MS_SHORT_RE = /^(?:ms|modelscope):([^@:]+\/[^@:]+)(?:@([^:]+))?(?::(.+))?$/i
const PLAIN_REPO_RE = /^([\w.-]+)\/([\w.-]+)$/

/**
 * Civitai runs one REST API, image CDN and download service behind two web front ends: civitai.com
 * shows safe-for-work content, civitai.red shows everything (civitai.green redirects to .com). API
 * answers, download URLs and keys work on either; only the page a person opens differs.
 */
export const CIVITAI_SITES = { sfw: 'https://civitai.com', nsfw: 'https://civitai.red' } as const

const CIVITAI_DOMAINS = ['civitai.com', 'civitai.red', 'civitai.green']

function isCivitaiHost(host: string): boolean {
  return CIVITAI_DOMAINS.some((domain) => host === domain || host.endsWith(`.${domain}`))
}

/** The same Civitai page on the front end that shows it: civitai.red for NSFW content (or a viewer browsing NSFW), civitai.com otherwise. Other URLs, including the image CDN, are returned unchanged. */
export function civitaiPageUrl(url: string, nsfw: boolean): string {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    return url
  }
  if (!CIVITAI_DOMAINS.some((domain) => parsed.hostname === domain || parsed.hostname === `www.${domain}`)) return url
  parsed.host = new URL(nsfw ? CIVITAI_SITES.nsfw : CIVITAI_SITES.sfw).host
  parsed.protocol = 'https:'
  return parsed.toString()
}

function isHfHost(host: string): boolean {
  return host === 'huggingface.co' || host.endsWith('.huggingface.co')
}

function isModelScopeHost(host: string): boolean {
  return host === 'modelscope.cn' || host.endsWith('.modelscope.cn') || host === 'www.modelscope.cn'
}

function parseCivitaiUrl(url: URL): Reference {
  const path = url.pathname

  let m = path.match(/^\/models\/(\d+)(?:\/.*)?$/)
  if (m) {
    const ref: Reference = { source: 'civitai', modelId: Number(m[1]) }
    const versionId = url.searchParams.get('modelVersionId')
    if (versionId) ref.versionId = Number(versionId)
    return ref
  }

  m = path.match(/^\/model-versions\/(\d+)$/)
  if (m) return { source: 'civitai', versionId: Number(m[1]) }

  m = path.match(/^\/api\/download\/models\/(\d+)$/)
  if (m) {
    const ref: Reference = { source: 'civitai', versionId: Number(m[1]) }
    const type = url.searchParams.get('type')
    void type // file selection, not part of the Reference itself
    return ref
  }

  throw new ReferenceParseError(url.toString())
}

function parseHfUrl(url: URL): Reference {
  const path = url.pathname.replace(/^\/+|\/+$/g, '')
  const parts = path.split('/').filter((p) => p.length > 0)
  if (parts.length < 2) throw new ReferenceParseError(url.toString())

  const ref: Reference = { source: 'hf', repo: `${parts[0]}/${parts[1]}` }
  if (parts.length > 2 && (parts[2] === 'tree' || parts[2] === 'blob' || parts[2] === 'resolve')) {
    const revision = parts[3]
    if (revision) ref.revision = revision
    if (parts.length > 4) {
      const filePath = parts.slice(4).join('/')
      if (filePath) ref.path = filePath
    }
  }
  return ref
}

function parseModelScopeUrl(url: URL): Reference {
  const path = url.pathname.replace(/^\/+|\/+$/g, '')
  const parts = path.split('/').filter((p) => p.length > 0)
  // URLs look like /models/<org>/<repo>, /models/<org>/<repo>/files, /models/<org>/<repo>/resolve/<rev>/<path>, /models/<org>/<repo>/file/view/<rev>/<path>
  if (parts.length < 3 || parts[0] !== 'models') throw new ReferenceParseError(url.toString())
  const ref: Reference = { source: 'modelscope', repo: `${parts[1]}/${parts[2]}` }
  if (parts.length > 3 && parts[3] === 'resolve') {
    const revision = parts[4]
    if (revision) ref.revision = revision
    if (parts.length > 5) {
      const filePath = parts.slice(5).join('/')
      if (filePath) ref.path = filePath
    }
  } else if (parts.length > 4 && parts[3] === 'file' && parts[4] === 'view') {
    const revision = parts[5]
    if (revision) ref.revision = revision
    if (parts.length > 6) {
      const filePath = parts.slice(6).join('/')
      if (filePath) ref.path = filePath
    }
  }
  return ref
}

function parseUrlReference(raw: string): Reference {
  let url: URL
  try {
    url = new URL(raw)
  } catch {
    throw new ReferenceParseError(raw)
  }
  const host = url.hostname.toLowerCase()
  if (isCivitaiHost(host)) return parseCivitaiUrl(url)
  if (isHfHost(host)) return parseHfUrl(url)
  if (isModelScopeHost(host)) return parseModelScopeUrl(url)
  return { source: 'url', url: raw }
}

export function parseReference(input: string): Reference {
  const raw = input.trim()
  if (!raw) throw new ReferenceParseError(input)

  let m = raw.match(CIVITAI_SHORT_RE)
  if (m) {
    const ref: Reference = { source: 'civitai', modelId: Number(m[1]) }
    if (m[2]) ref.versionId = Number(m[2])
    return ref
  }

  m = raw.match(AIR_RE)
  if (m) return { source: 'civitai', modelId: Number(m[1]), versionId: Number(m[2]) }

  if (SHA256_RE.test(raw)) return { source: 'civitai-hash', sha256: raw.toLowerCase() }

  m = raw.match(HF_SHORT_RE)
  if (m) {
    const ref: Reference = { source: 'hf', repo: m[1] }
    if (m[2]) ref.revision = m[2]
    if (m[3]) ref.path = m[3]
    return ref
  }

  m = raw.match(MS_SHORT_RE)
  if (m) {
    const ref: Reference = { source: 'modelscope', repo: m[1] }
    if (m[2]) ref.revision = m[2]
    if (m[3]) ref.path = m[3]
    return ref
  }

  if (/^https?:\/\//i.test(raw)) return parseUrlReference(raw)

  m = raw.match(PLAIN_REPO_RE)
  if (m) return { source: 'hf', repo: `${m[1]}/${m[2]}` }

  throw new ReferenceParseError(input)
}

export function formatReference(ref: Reference): string {
  switch (ref.source) {
    case 'civitai':
      if (ref.modelId != null) {
        return ref.versionId != null ? `civitai:${ref.modelId}@${ref.versionId}` : `civitai:${ref.modelId}`
      }
      // version-only: no short form parses back to this, so print the URL form instead
      return `https://civitai.com/model-versions/${ref.versionId}`
    case 'civitai-hash':
      return ref.sha256
    case 'hf': {
      let s = `hf:${ref.repo}`
      if (ref.revision) s += `@${ref.revision}`
      if (ref.path) s += `:${ref.path}`
      return s
    }
    case 'modelscope': {
      let s = `modelscope:${ref.repo}`
      if (ref.revision) s += `@${ref.revision}`
      if (ref.path) s += `:${ref.path}`
      return s
    }
    case 'url':
      return ref.url
  }
}

// --- Identity keys ---------------------------------------------------------------------------

/**
 * Canonical keys for "this source model" and "this version of it", so a search hit, a download
 * job's ref and an installed record can be matched without resolving anything:
 * `civitai:<modelId>` / `civitai:<modelId>@<versionId>`, `hf:<repo>` / `hf:<repo>@<revision>`
 * (the repo lower-cased: the Hub treats repo ids case-insensitively). A reference without a
 * version (`hf:org/repo`) has only a model key; one without a Civitai model id (a bare version
 * URL, a hash) has none until it is resolved.
 */
export type SourceKeys = { model: string; version?: string }

/** The model key of a search hit or model detail (`SearchHit.source` + `SearchHit.id`). */
export function sourceModelKey(source: SourceId, id: string): string {
  return source === 'hf' ? `hf:${id.toLowerCase()}` : source === 'modelscope' ? `modelscope:${id.toLowerCase()}` : `civitai:${id}`
}

/** Keys of a parsed reference; null when it names no source model (a URL, a hash, a version-only Civitai link). */
export function keysOfReference(ref: Reference): SourceKeys | null {
  switch (ref.source) {
    case 'civitai': {
      if (ref.modelId == null) return null
      const model = sourceModelKey('civitai', String(ref.modelId))
      return ref.versionId != null ? { model, version: `${model}@${ref.versionId}` } : { model }
    }
    case 'hf': {
      const model = sourceModelKey('hf', ref.repo)
      return ref.revision ? { model, version: `${model}@${ref.revision}` } : { model }
    }
    case 'modelscope': {
      const model = sourceModelKey('modelscope', ref.repo)
      return ref.revision ? { model, version: `${model}@${ref.revision}` } : { model }
    }
    default:
      return null
  }
}

/** Keys of a reference as typed or stored (a job's `params.ref`); null when it does not parse or names no source model. */
export function keysOfRef(ref: string): SourceKeys | null {
  try {
    return keysOfReference(parseReference(ref))
  } catch {
    return null
  }
}

/** The pinned reference an installed record came from: `civitai:<model>@<version>`, `hf:<repo>@<commit>`, `local:<record id>` (forged in AIStudio), or the URL. */
export function referenceOf(source: SourceRef): string {
  switch (source.type) {
    case 'civitai':
      return `civitai:${source.modelId}@${source.versionId}`
    case 'hf':
      return `hf:${source.repo}@${source.commit}`
    case 'modelscope':
      return `modelscope:${source.repo}@${source.commit}`
    case 'url':
      return source.url
    case 'local':
      return `local:${source.id}`
  }
}

// --- AIR printing --------------------------------------------------------------------------

/**
 * Ecosystem tokens confirmed from Civitai's published AIR examples: `sd1`, `sdxl`, `flux1`.
 * The rest (`qwen`, `wan`, `krea2`, `hunyuan3d`, `svd`, `qwen3`) are this project's best-effort
 * extension of the same scheme for families Civitai's AIR spec doesn't document yet — expect to
 * correct them against real Civitai AIR strings once those models have AIR-bearing versions.
 */
const AIR_ECOSYSTEM_BY_ROOT: Record<string, string> = {
  sd15: 'sd1',
  sdxl: 'sdxl',
  flux1: 'flux1',
  'qwen-image': 'qwen',
  wan: 'wan',
  krea2: 'krea2',
  hunyuan3d: 'hunyuan3d',
  svd: 'svd',
  qwen3: 'qwen3',
}

function airEcosystem(family: string | null): string {
  if (!family) return 'unknown'
  const lineage = familyLineage(family)
  const root = lineage.length > 0 ? lineage[lineage.length - 1] : family
  return AIR_ECOSYSTEM_BY_ROOT[root] ?? root
}

/** AIR type tokens confirmed from Civitai's published AIR examples: `model`, `lora`. The rest
 * follow the same documented resource-type vocabulary Civitai uses elsewhere in its API. */
const AIR_TYPE_BY_KIND: Partial<Record<Kind, string>> = {
  checkpoint: 'model',
  'diffusion-model': 'model',
  lora: 'lora',
  embedding: 'embedding',
  controlnet: 'controlnet',
  vae: 'vae',
  upscaler: 'upscaler',
}

export function airFor(kind: Kind | null, family: string | null, modelId: number, versionId: number): string {
  const ecosystem = airEcosystem(family)
  const type = (kind && AIR_TYPE_BY_KIND[kind]) || 'other'
  return `urn:air:${ecosystem}:${type}:civitai:${modelId}@${versionId}`
}
