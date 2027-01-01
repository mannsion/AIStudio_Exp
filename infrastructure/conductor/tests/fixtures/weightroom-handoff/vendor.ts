import { lstat } from 'node:fs/promises'
/** A side-effect-free vendor stand-in: checks transient delivery without exposing credential values. */
const digest = async (value: string) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)))].map((byte) => byte.toString(16).padStart(2, '0')).join('')
const absent = async (path: string) => { try { await lstat(path); return false } catch (error) { if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') return true; throw error } }
const result = {
  ok: true,
  keys: { hf: Boolean(process.env['HF_TOKEN']), civitai: Boolean(process.env['CIVITAI_API_KEY']) },
  digests: { hf: await digest(process.env['HF_TOKEN'] ?? ''), civitai: await digest(process.env['CIVITAI_API_KEY'] ?? '') },
  aliasesCleared: !process.env['HUGGING_FACE_HUB_TOKEN'] && !process.env['CIVITAI_TOKEN'],
  consumed: await absent('/run/aistudio/bootstrap.json') && await absent('/run/aistudio/waiting'),
}
const server = Bun.serve({ hostname: '127.0.0.1', port: 8793, fetch: (request) => new URL(request.url).pathname === '/api/health' ? Response.json(result) : new Response(null, { status: 404 }) })
for (const signal of ['SIGTERM', 'SIGINT'] as const) process.on(signal, () => { void server.stop(true).then(() => process.exit(0)) })
