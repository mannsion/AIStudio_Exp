import type { ModelRecord, SourcePage } from '../../core/mod.ts'
import type { ToolSchema } from './client.ts'
import { allowance, clip, examplesDigest, pageDigest, spend } from './digest.ts'
import type { ToolBudget } from './digest.ts'

/** Hosts `fetch_url` may read from — the sources a model's page itself links to. Nothing else. */
const ALLOWED_FETCH_HOSTS = ['huggingface.co', 'civitai.com', 'modelscope.cn', 'github.com', 'raw.githubusercontent.com']

export type ToolContext = {
  record: ModelRecord
  page: SourcePage | null
  card: string | null
  /** Never carries the assistant's own API key — `fetch_url` only ever reaches the allowlisted hosts above. */
  fetch: typeof fetch
  /** What this run may still read (`inputBudgetChars`); every tool output counts against it. Absent: unbounded (tests). */
  budget?: ToolBudget
}

/** Every string a tool call actually returned this run — the corpus `evidence.ts` checks quotes against. */
export type ToolOutput = { name: string; text: string }

const evidenceField = {
  type: 'object',
  required: ['value', 'evidence'],
  additionalProperties: false,
  properties: {
    value: {},
    evidence: {
      type: 'array',
      items: {
        type: 'object',
        required: ['url', 'quote'],
        additionalProperties: false,
        properties: { url: { type: 'string' }, quote: { type: 'string' } },
      },
    },
  },
}

export const TOOL_SCHEMAS: ToolSchema[] = [
  {
    type: 'function',
    function: {
      name: 'read_model',
      description: "The record's own facts: name, version, kind, family, files, base model, trigger words, tags, header metadata claims. No arguments.",
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_page',
      description: "The stored source page as a digest: facts, model card, README, description, and every version's base model, trigger words and notes (long text is cut to fit). No arguments.",
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'read_examples',
      description: "The example images' generation settings: a tally of the settings used, then each distinct example's prompt, negative prompt, sampler, scheduler, steps, cfg and size (as many as fit; embedded workflows are left out). No arguments.",
      parameters: { type: 'object', properties: {}, additionalProperties: false },
    },
  },
  {
    type: 'function',
    function: {
      name: 'fetch_url',
      description:
        'GET text from a link the page itself gives (huggingface.co model README/API, civitai.com/api/v1/…, github.com or raw.githubusercontent.com). Size-capped by what is left of the reading budget, text only.',
      parameters: {
        type: 'object',
        required: ['url'],
        additionalProperties: false,
        properties: { url: { type: 'string', description: 'Absolute URL on an allowed host.' } },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'submit_profile',
      description:
        'The final model profile. recipe is {steps, cfg, sampler (ComfyUI name), scheduler (ComfyUI name)} as numbers/names (a stated "25+" is 25; a range "3-6" is its middle rounded to 0.5); loraStrength is {min, max, recommended}; negative is the author\'s recommended negative prompt verbatim; warnings are plain-word incompatibilities (breaking samplers, turbo/distill LoRAs, strengths). Every field is optional except its own evidence: leave a field out entirely when there is no verbatim quote for it. Every quote must be copied exactly from text read_model/read_page/read_examples/fetch_url returned.',
      parameters: {
        type: 'object',
        required: [],
        additionalProperties: false,
        properties: {
          summary: { type: 'string', description: 'One or two plain sentences about what the model is.' },
          recipe: evidenceField,
          sizes: evidenceField,
          triggerWords: evidenceField,
          promptStyle: evidenceField,
          negative: evidenceField,
          loraStrength: evidenceField,
          derivedFrom: evidenceField,
          warnings: { type: 'array', items: evidenceField },
        },
      },
    },
  },
]

function pretty(value: unknown): string {
  return JSON.stringify(value, null, 2)
}

/** `read_model`: the record's own facts, nothing fetched. */
function readModel(record: ModelRecord, limit: number): string {
  return clip(pretty({
    name: record.name,
    version: record.version,
    kind: record.classification.kind,
    family: record.classification.family,
    baseModel: record.baseModel,
    triggerWords: record.triggerWords,
    tags: record.tags,
    files: record.files.map((f) => ({ name: f.name, role: f.role, format: f.format, size: f.size })),
    claims: record.classification.claims,
    description: record.description === undefined ? undefined : clip(record.description, Math.floor(limit / 2)),
  }), limit)
}

async function fetchUrl(fetchImpl: typeof fetch, rawUrl: string, limit: number, signal?: AbortSignal): Promise<string> {
  let url: URL
  try {
    url = new URL(rawUrl)
  } catch {
    return `error: not a valid absolute URL: ${rawUrl}`
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') return `error: refused scheme ${url.protocol}`
  if (!ALLOWED_FETCH_HOSTS.some((host) => url.hostname === host || url.hostname.endsWith(`.${host}`))) {
    return `error: ${url.hostname} is not on the allowlist (${ALLOWED_FETCH_HOSTS.join(', ')})`
  }
  const timeout = AbortSignal.timeout(15_000)
  const response = await fetchImpl(url.toString(), { signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
  if (!response.ok) return `error: HTTP ${response.status} for ${url.toString()}`
  const body = await response.text()
  return clip(body, limit)
}

/** Runs one tool call (everything but `submit_profile`, which the learn loop handles itself). */
export async function runTool(name: string, args: Record<string, unknown>, context: ToolContext, signal?: AbortSignal): Promise<string> {
  const budget = context.budget ?? { total: Number.MAX_SAFE_INTEGER, used: 0 }
  const take = (share: number) => allowance(budget, share)
  const exhausted = 'error: the reading budget for this model is used up; submit what you have found'
  switch (name) {
    case 'read_model':
      return spend(budget, readModel(context.record, Math.max(1_000, take(0.15))))
    case 'read_page': {
      const limit = take(0.45)
      return limit < 500 ? exhausted : spend(budget, pageDigest(context.page, context.card, limit))
    }
    case 'read_examples': {
      const limit = take(0.3)
      return limit < 500 ? exhausted : spend(budget, examplesDigest(context.page, limit))
    }
    case 'fetch_url': {
      const limit = take(0.4)
      return limit < 500 ? exhausted : spend(budget, await fetchUrl(context.fetch, String(args.url ?? ''), limit, signal))
    }
    default:
      return `error: unknown tool ${name}`
  }
}
