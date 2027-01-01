import type { ModelRecord, SourcePage } from '../../core/mod.ts'

/** Minimal fixture record for assistant tests — no network, no weights. */
export function fixtureRecord(overrides: Partial<ModelRecord> = {}): ModelRecord {
  return {
    schema: 1,
    id: '01JTESTMODEL00000000000000',
    name: 'Test Turbo LoRA',
    version: 'v1',
    source: { type: 'civitai', modelId: 123, versionId: 456 },
    files: [{ path: 'store/01JTESTMODEL00000000000000/model.safetensors', name: 'model.safetensors', size: 1024, sha256: 'abc123', role: 'model', format: 'safetensors' }],
    classification: { kind: 'lora', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
    overrides: {},
    triggerWords: [],
    tags: [],
    media: [],
    nsfw: false,
    links: [],
    origin: { via: 'download', at: '2026-01-01T00:00:00Z' },
    createdAt: '2026-01-01T00:00:00Z',
    updatedAt: '2026-01-01T00:00:00Z',
    ...overrides,
  }
}

export function fixturePage(overrides: Partial<SourcePage> = {}): SourcePage {
  return {
    schema: 1,
    source: 'civitai',
    fetchedAt: '2026-01-01T00:00:00Z',
    url: 'https://civitai.com/models/123',
    raw: { id: 123 },
    readme: undefined,
    gallery: [],
    ...overrides,
  }
}

/** A tiny local Bun.serve fixture server, same pattern as packages/http/tests/test-server.ts. No real network. */
export function startServer(handler: (req: Request) => Response | Promise<Response>) {
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: handler })
  return {
    port: server.port!,
    origin: `http://127.0.0.1:${server.port}`,
    close: () => server.stop(true),
  }
}
