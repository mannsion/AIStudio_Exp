import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import type { ByteSource, Source } from '../../core/src/ports.ts'
import type { RemoteFile, Resolution } from '../../core/src/types.ts'
import { createServer } from '../src/server.ts'

/**
 * Shared fixtures for the server's HTTP tests: a fake Hugging Face source (one small real
 * safetensors VAE, no network), a server spun up against a temp home, and a poll-until helper
 * for a job to reach a state.
 */

/** A tiny but real safetensors file shaped like an SDXL VAE (fp32). */
export function vaeSafetensors(): Uint8Array {
  const names = ['decoder.conv_in.weight', 'decoder.conv_out.weight', 'encoder.conv_in.weight', 'encoder.conv_out.weight', 'quant_conv.weight', 'post_quant_conv.weight']
  const header: Record<string, unknown> = {}
  let offset = 0
  for (const name of names) {
    header[name] = { dtype: 'F32', shape: [2, 2], data_offsets: [offset, offset + 16] }
    offset += 16
  }
  const json = new TextEncoder().encode(JSON.stringify(header))
  const bytes = new Uint8Array(8 + json.length + offset)
  new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true)
  bytes.set(json, 8)
  for (let i = 8 + json.length; i < bytes.length; i++) bytes[i] = i % 251
  return bytes
}

export async function sha256(bytes: Uint8Array) {
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>))].map((b) => b.toString(16).padStart(2, '0')).join('')
}

/** `page` throws while `pageFails.on` is set, so tests can prove a failed resync changes nothing. */
export const pageFails = { on: false }

export async function fakeHuggingFace(): Promise<Source> {
  const weights = vaeSafetensors()
  const diffusers = vaeSafetensors()
  diffusers[diffusers.length - 1] ^= 1
  const config = new TextEncoder().encode('{"_class_name":"AutoencoderKL"}')
  const files: (RemoteFile & { body: Uint8Array })[] = [
    { path: 'sdxl_vae.safetensors', name: 'sdxl_vae.safetensors', size: weights.length, sha256: await sha256(weights), format: 'safetensors', url: 'https://huggingface.co/x', body: weights },
    { path: 'diffusion_pytorch_model.safetensors', name: 'diffusion_pytorch_model.safetensors', size: diffusers.length, sha256: await sha256(diffusers), format: 'safetensors', url: 'https://huggingface.co/y', body: diffusers },
    { path: 'config.json', name: 'config.json', size: config.length, sha256: await sha256(config), format: 'other', url: 'https://huggingface.co/z', body: config },
  ]
  const resolution: Resolution = {
    source: { type: 'hf', repo: 'stabilityai/sdxl-vae', commit: 'a'.repeat(40), paths: ['sdxl_vae.safetensors'] },
    name: 'sdxl-vae', kind: 'vae', family: 'sdxl',
    files: files.map(({ body: _body, ...file }) => file),
    selected: ['sdxl_vae.safetensors'],
    meta: { card: '# SDXL VAE\n\nThe SDXL autoencoder.', triggerWords: [], tags: ['vae'], nsfw: false, images: [{ url: 'https://huggingface.co/preview.png', nsfwLevel: 1, kind: 'image' }], url: 'https://huggingface.co/stabilityai/sdxl-vae' },
    claims: [{ attr: 'family', value: 'sdxl', from: 'hf.repo', weight: 0.6 }],
  }
  return {
    id: 'hf',
    search: () => Promise.resolve({ hits: [], next: null }),
    detail: () => Promise.reject(new Error('not used')),
    resolve: () => Promise.resolve(structuredClone(resolution)),
    page: () => pageFails.on
      ? Promise.reject(new Error('page unavailable'))
      : Promise.resolve({
        schema: 1, source: 'hf', fetchedAt: new Date().toISOString(), url: resolution.meta.url,
        raw: { id: 'stabilityai/sdxl-vae', tags: ['vae'] }, readme: '# SDXL VAE\n\nUse it with any SDXL checkpoint.',
        gallery: [{ url: 'https://huggingface.co/preview.png', nsfwLevel: 1, kind: 'image' }, { url: 'https://huggingface.co/example.png', nsfwLevel: 1, kind: 'image', meta: { prompt: 'a lighthouse' } }],
      }),
    bytes(file): ByteSource {
      const body = files.find((item) => item.path === file.path)!.body
      return {
        name: file.name, size: body.length, sha256: file.sha256,
        get(range) {
          if (!range) return Promise.resolve(new Response(body as Uint8Array<ArrayBuffer>, { status: 200, headers: { 'content-length': String(body.length) } }))
          const slice = body.slice(range.start, range.end + 1)
          return Promise.resolve(new Response(slice, { status: 206, headers: { 'content-length': String(slice.length), 'content-range': `bytes ${range.start}-${range.end}/${body.length}` } }))
        },
      }
    },
  }
}

export type ServerCtx = { url: string; token: string; home: string; app: { fetch: (request: Request) => Response | Promise<Response> } }

export async function withServer(run: (ctx: ServerCtx) => Promise<void>, build: Partial<Parameters<typeof createServer>[0]> = {}) {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-api-'))
  const server = await createServer({
    home,
    env: {},
    sources: { hf: await fakeHuggingFace() },
    media: () => Promise.resolve({ bytes: new Uint8Array([0x89, 0x50, 0x4e, 0x47]), contentType: 'image/png' }),
    ...build,
  })
  const http = Bun.serve({ hostname: '127.0.0.1', port: 0, idleTimeout: 0, fetch: server.app.fetch })
  try {
    await run({ url: `http://127.0.0.1:${http.port}`, token: server.token, home, app: server.app })
  } finally {
    server.close()
    await http.stop(true)
    await rm(home, { recursive: true, force: true })
  }
}

export async function until<T>(check: () => Promise<T | null>, ms = 10000): Promise<T> {
  const end = Date.now() + ms
  while (Date.now() < end) {
    const value = await check()
    if (value) return value
    await new Promise((done) => setTimeout(done, 25))
  }
  throw new Error('timed out')
}
