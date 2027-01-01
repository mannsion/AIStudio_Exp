import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { parseArgs as nodeParseArgs } from 'node:util'
import { parseReference, searchQueryFor, TARGETS, planFor } from '../core/mod.ts'
import type { LibraryApi } from '../core/src/ports.ts'
import type { Job, JobProgress, ModelSummary, SearchHit, SourceId, ViewLink } from '../core/src/types.ts'
import { createClient } from '../client/mod.ts'
import type { EnsureItemResult, WeightroomClient } from '../client/mod.ts'
import { createHttp, createMediaFetcher } from '../http/mod.ts'
import { openLibrary } from '../library/mod.ts'
import { createSources, MEDIA_HOSTS, processHome } from '../server/mod.ts'
import { createServer } from '../server/src/server.ts'
import { loginCode } from '../server/src/auth.ts'
import { tokenPath } from '../server/src/access.ts'
import { ensureItem } from '../server/src/ensure.ts'
import { resolveFileSelection } from '../server/src/selection.ts'
import { parseManifest } from './manifest.ts'

/**
 * `weightroom` — the command line. Works directly on a weightroom home (local
 * mode); `serve` runs the service, `ui` prints the browser link.
 *
 * Remote mode: with `--server <url>` or `WEIGHTROOM_URL` set, the commands that change the
 * library (`pull`, `ensure`, `views --mode`) drive the running server's HTTP API
 * instead of the packages directly — so a CLI download shows up in every UI. The server URL may
 * carry a path prefix (e.g. `http://127.0.0.1:3000/weightroom` behind Traefik). The bearer token
 * comes from `WEIGHTROOM_TOKEN`, else `<home>/state/api.token` (never printed).
 *
 * Global: --home <dir> (else WEIGHTROOM_HOME, else the OS cache dir), --json.
 */
const HELP = `weightroom — model management

  home                         print the library location
  serve [--bind] [--port]      run the service (API + web UI)
  ui [--port]                  print a single-use login link for the web UI (valid 5 minutes)
  search <query> [--source civitai|hf] [--kind lora] [--family illustrious] [--nsfw]
  info <ref>                   resolve a reference: version, files, selection
  pull <ref> [--as <folder>/<name>] [--view comfyui|llm] [--folder] [--files a,b] [--exclude a,b]
                                [--sha256 <hex>] [--unsafe] [--no-wait] [--from <dir> [--move]]
                                download into the library; --as overrides the default placement;
                                --from takes files already on this machine when their sha256 matches
                                the source (only the metadata is downloaded), --move removes them there
  ensure <manifest.json> [--dry-run] [--no-wait]
                                make a manifest's models present: downloads what's missing, links
                                what's already stored by sha256, reports what's already there.
                                --dry-run checks only (no links added, no jobs queued) and reports
                                present/linkable/queued/missing — an item's "ref" may be omitted
                                when "sha256" is given, to check a locally produced file
  ls [--kind] [--family] [--q] list installed models
  show <id>                    one model's record
  rm <id> [--keep-files]       remove a model
  verify                       re-hash files with a known SHA-256
  resync <id> | --all          re-fetch a model's (or every model's) page, card and metadata from
                                its pinned source; keeps overrides, notes and files
  views [--mode symlink|hardlink] [--view comfyui|llm]
                                show or rebuild the views, or switch one's link mode
  targets | plan <target>      consumers and what each has installed

Remote mode: --server <url> (else WEIGHTROOM_URL) routes pull/ensure/views --mode to a
running server; the token comes from WEIGHTROOM_TOKEN or <home>/state/api.token.

refs: civitai:<model>[@<version>], Civitai URLs, urn:air:…, <sha256>, hf:<org>/<repo>[@<rev>][:<path>], Hugging Face URLs`

const parsed = nodeParseArgs({
  args: process.argv.slice(2),
  options: {
    home: { type: 'string' },
    source: { type: 'string' },
    kind: { type: 'string' },
    family: { type: 'string' },
    q: { type: 'string' },
    mode: { type: 'string' },
    file: { type: 'string', multiple: true },
    bind: { type: 'string' },
    port: { type: 'string' },
    as: { type: 'string' },
    view: { type: 'string' },
    files: { type: 'string' },
    exclude: { type: 'string' },
    sha256: { type: 'string' },
    server: { type: 'string' },
    from: { type: 'string' },
    json: { type: 'boolean' },
    nsfw: { type: 'boolean' },
    'dry-run': { type: 'boolean' },
    'keep-files': { type: 'boolean' },
    help: { type: 'boolean' },
    folder: { type: 'boolean' },
    unsafe: { type: 'boolean' },
    'no-wait': { type: 'boolean' },
    move: { type: 'boolean' },
    all: { type: 'boolean' },
  },
  allowPositionals: true,
})
const args = parsed.values
const [command, ...rest] = parsed.positionals
const json = Boolean(args.json)
const serverUrl = (args.server?.trim() || process.env.WEIGHTROOM_URL?.trim() || '').replace(/\/+$/, '') || undefined
const hostOs = process.platform === 'win32' ? 'windows' : process.platform

function out(value: unknown, human: () => void) {
  if (json) console.log(JSON.stringify(value, null, 2))
  else human()
}

function bytes(n: number | null | undefined) {
  if (!n) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let value = n
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit++
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`
}

function progressLine(progress: Partial<JobProgress>, state: JobProgress) {
  Object.assign(state, progress)
  if (json || !process.stdout.isTTY) return
  const pct = state.bytesTotal ? ` ${((state.bytesDone / state.bytesTotal) * 100).toFixed(1)}%` : ''
  const speed = state.speed ? ` ${bytes(state.speed)}/s` : ''
  const eta = state.eta ? ` ${Math.ceil(state.eta / 60)} min left` : ''
  const line = `${state.stage}${pct} ${bytes(state.bytesDone)}${state.bytesTotal ? ` / ${bytes(state.bytesTotal)}` : ''}${speed}${eta} ${state.current ?? ''}`
  process.stdout.write(`\r\x1b[2K${line.slice(0, (process.stdout.columns ?? 120) - 1)}`)
}

function emptyProgress(): JobProgress {
  return { stage: 'queued', bytesDone: 0, bytesTotal: null, filesDone: 0, filesTotal: null, speed: 0, eta: null }
}

function runProgress() {
  const state = emptyProgress()
  let last = { at: Date.now(), bytes: 0 }
  return (patch: Partial<JobProgress>) => {
    if (patch.bytesDone !== undefined) {
      const now = Date.now()
      if (now - last.at >= 1000) {
        state.speed = ((patch.bytesDone - last.bytes) * 1000) / (now - last.at)
        state.eta = state.bytesTotal && state.speed > 0 ? (state.bytesTotal - patch.bytesDone) / state.speed : null
        last = { at: now, bytes: patch.bytesDone }
      }
    }
    progressLine(patch, state)
  }
}

/** Polls a remote job to completion, printing the server's own (already-smoothed) progress. */
async function followJob(client: WeightroomClient, jobId: string): Promise<Job> {
  const state = emptyProgress()
  for (;;) {
    const job = await client.job(jobId)
    progressLine(job.progress, state)
    if (job.state === 'done' || job.state === 'failed' || job.state === 'cancelled') return job
    await new Promise((done) => setTimeout(done, 500))
  }
}

/** Polls several remote jobs at once, printing one aggregated progress line until all finish. */
async function followJobs(client: WeightroomClient, jobIds: string[]): Promise<Job[]> {
  const state = emptyProgress()
  const finished = new Map<string, Job>()
  for (;;) {
    const jobs = await Promise.all(jobIds.map((id) => finished.get(id) ?? client.job(id)))
    for (const job of jobs) if (job.state === 'done' || job.state === 'failed' || job.state === 'cancelled') finished.set(job.id, job)
    const bytesDone = jobs.reduce((sum, j) => sum + j.progress.bytesDone, 0)
    const bytesTotal = jobs.every((j) => j.progress.bytesTotal !== null) ? jobs.reduce((sum, j) => sum + (j.progress.bytesTotal ?? 0), 0) : null
    const speed = jobs.reduce((sum, j) => sum + j.progress.speed, 0)
    const running = jobs.find((j) => j.state === 'running')
    progressLine({ stage: running?.progress.stage ?? 'queued', bytesDone, bytesTotal, speed, current: `${finished.size}/${jobIds.length} done` }, state)
    if (finished.size >= jobIds.length) return [...finished.values()]
    await new Promise((done) => setTimeout(done, 500))
  }
}

function summaryLine(item: ModelSummary) {
  return `${item.id}  ${item.kind.padEnd(15)} ${(item.family ?? '—').padEnd(22)} ${bytes(item.size).padStart(8)}  ${item.name}`
}

function hitLine(hit: SearchHit) {
  return `${hit.source}:${hit.id}`.padEnd(28) + ` ${(hit.kind ?? '—').padEnd(15)} ${(hit.family ?? hit.baseModel ?? '—').padEnd(22)} ${hit.name}`
}

function ensureLine(item: EnsureItemResult): string {
  const place = `${item.link.view}/${item.link.folder}/${item.link.name}`
  const extra = item.modelId ? ` (${item.modelId})` : item.jobId ? ` (job ${item.jobId})` : ''
  return `${item.state.padEnd(9)} ${place}${extra}`
}

function printViewResults(results: { view: string; created: number; removed: number; unchanged: number; errors: { path: string; error: string }[] }[], home: string) {
  results.forEach((result) =>
    console.log(`${result.view}: ${result.created} created, ${result.removed} removed, ${result.unchanged} unchanged${result.errors.length ? `, ${result.errors.length} errors` : ''}  (${join(home, 'views', result.view)})`)
  )
}

/** `--as <folder>/<name>` → a ViewLink: splits at the first '/'. */
function parseAs(value: string, view: 'comfyui' | 'llm'): ViewLink {
  const slash = value.indexOf('/')
  if (slash <= 0 || slash === value.length - 1) throw new Error(`--as must be "<folder>/<name>" (got ${JSON.stringify(value)})`)
  return { view, folder: value.slice(0, slash), name: value.slice(slash + 1) }
}

/** Merges a repeatable flag (`--file a --file b`) with a comma list (`--files a,b`). */
function parseList(repeated: string[] | undefined, commaList: string | undefined): string[] | undefined {
  const combined = [...(repeated ?? []), ...(commaList ? commaList.split(',').map((s) => s.trim()).filter(Boolean) : [])]
  return combined.length ? combined : undefined
}

function services() {
  const env: Record<string, string | undefined> = process.env
  const http = createHttp({ userAgent: 'weightroom-cli/0.1.0' })
  return {
    sources: createSources(env).sources,
    media: createMediaFetcher(http, { allowHosts: MEDIA_HOSTS, maxBytes: 25 * 1024 * 1024 }),
  }
}

/** The bearer token for remote mode: WEIGHTROOM_TOKEN, else `<home>/state/api.token`. Never printed. */
async function resolveToken(home: string): Promise<string> {
  const envToken = process.env.WEIGHTROOM_TOKEN
  if (envToken) return envToken
  const path = tokenPath(home, hostOs)
  try {
    return (await readFile(path, 'utf8')).trim()
  } catch {
    throw new Error(`No API token: set WEIGHTROOM_TOKEN or ensure ${path} exists (the server creates it on first start).`)
  }
}

async function remoteClient(home: string): Promise<WeightroomClient> {
  return createClient({ baseUrl: serverUrl!, token: await resolveToken(home) })
}

function failJob(job: Job): never {
  console.error(`weightroom: ${job.error ?? 'job failed'}`)
  process.exit(1)
}

async function main() {
  if (!command || args.help) {
    console.log(HELP)
    return
  }
  const home = processHome(args.home)
  const signal = new AbortController().signal

  switch (command) {
    case 'home':
      return console.log(home)

    case 'serve': {
      const server = await createServer({ home })
      const hostname = args.bind || process.env.WEIGHTROOM_BIND || '127.0.0.1'
      const port = Number(args.port || process.env.WEIGHTROOM_PORT || 8793)
      console.log(`weightroom on http://${hostname}:${port} · home ${home}\nbrowser: http://127.0.0.1:${port}/auth?code=${loginCode(server.token)}   (single use, valid 5 minutes; \`weightroom ui\` makes another)`)
      Bun.serve({ hostname, port, idleTimeout: 0, fetch: server.app.fetch })
      await new Promise(() => {})
      return
    }

    case 'ui': {
      const token = (await readFile(tokenPath(home, hostOs), 'utf8')).trim()
      const port = Number(args.port || process.env.WEIGHTROOM_PORT || 8793)
      return console.log(`http://127.0.0.1:${port}/auth?code=${loginCode(token)}   (single use, valid 5 minutes)`)
    }

    case 'search': {
      const { sources } = services()
      const source = (args.source || 'civitai') as SourceId
      const src = sources[source]
      if (!src) throw new Error(`Source ${source} is not available.`)
      // --kind/--family in each source's own words (Civitai types and base models, Hub tags)
      const query = searchQueryFor(source, { q: rest.join(' ') || args.q, kind: args.kind as never, family: args.family, nsfw: args.nsfw, limit: 20 })
      const page = await src.search(query, signal)
      return out(page, () => page.hits.forEach((hit) => console.log(hitLine(hit))))
    }

    case 'info': {
      const { sources } = services()
      const ref = parseReference(rest.join(' '))
      const source = sources[ref.source === 'civitai-hash' ? 'civitai' : ref.source as SourceId]
      if (!source) throw new Error(`Source ${ref.source} is not available.`)
      const resolution = await source.resolve(ref, signal)
      return out(resolution, () => {
        console.log(`${resolution.name}${resolution.version ? ` · ${resolution.version}` : ''}  [${resolution.kind ?? '?'} · ${resolution.family ?? '?'}]`)
        for (const file of resolution.files) console.log(`  ${resolution.selected.includes(file.path) ? '*' : ' '} ${bytes(file.size).padStart(8)}  ${file.format.padEnd(11)} ${file.path}`)
        if (resolution.meta.triggerWords.length) console.log(`  trigger words: ${resolution.meta.triggerWords.join(', ')}`)
      })
    }

    case 'pull': {
      const refArg = rest.join(' ')
      if (!refArg) throw new Error('weightroom pull <ref>')
      const view = (args.view as 'comfyui' | 'llm' | undefined) ?? 'comfyui'
      const link = args.as ? parseAs(args.as, view) : undefined
      const asFolder = Boolean(args.folder)
      const files = parseList(args.file, args.files)
      const exclude = parseList(undefined, args.exclude)
      const sha256 = args.sha256
      // --from: files already on this machine, adopted when their sha256 matches the source (metadata still downloaded)
      const from = args.from ? { dir: args.from, move: Boolean(args.move) } : undefined
      if (from && serverUrl) throw new Error('--from adopts files on this machine: run it without --server (the service cannot see them)')

      if (serverUrl) {
        const client = await remoteClient(home)
        const job = await client.download({ ref: refArg, files, exclude, allowUnsafe: Boolean(args.unsafe), link, asFolder, sha256 })
        if (args['no-wait']) return out(job, () => console.log(`queued ${job.id}`))
        const done = await followJob(client, job.id)
        if (!json) console.log()
        if (done.state === 'failed') failJob(done)
        return out(done, () => console.log(`installed ${done.modelIds[0] ?? ''}`))
      }

      const { sources, media } = services()
      const library: LibraryApi = await openLibrary(home, { create: true })
      const ref = parseReference(refArg)
      const source = sources[ref.source === 'civitai-hash' ? 'civitai' : ref.source as SourceId]
      if (!source) throw new Error(`Source ${ref.source} is not available.`)
      const resolution = await source.resolve(ref, signal)
      const selected = resolveFileSelection(resolution, files, exclude) ?? (args.unsafe ? resolution.selected : undefined)
      const record = await library.install(resolution, { files: selected, link, asFolder, from, sources, media, progress: runProgress(), signal })
      if (sha256 && !record.files.some((f) => f.sha256 === sha256)) {
        throw new Error(`expected sha256 ${sha256} but the installed file(s) have ${record.files.map((f) => f.sha256).filter(Boolean).join(', ') || 'none'}`)
      }
      if (!json) console.log()
      return out(record, () => console.log(`installed ${record.id} ${record.name}\n  ${record.links.map((l) => `${l.view}: ${l.folder}/${l.name}`).join('\n  ')}`))
    }

    case 'ensure': {
      const manifestPath = rest[0]
      if (!manifestPath) throw new Error('weightroom ensure <manifest.json>')
      const items = parseManifest(JSON.parse(await readFile(manifestPath, 'utf8'))
      const dryRun = Boolean(args['dry-run'])
      const noWait = Boolean(args['no-wait'])

      if (serverUrl) {
        const client = await remoteClient(home)
        const response = await client.ensure({ models: items, dryRun })
        if (!json) response.items.forEach((item) => console.log(ensureLine(item)))
        let failed = false
        if (!dryRun && !noWait) {
          const jobIds = response.items.map((item) => item.jobId).filter((id): id is string => Boolean(id))
          if (jobIds.length) {
            const jobs = await followJobs(client, jobIds)
            if (!json) console.log()
            for (const job of jobs.filter((j) => j.state === 'failed')) console.log(`failed: ${job.title}: ${job.error}`)
            failed = jobs.some((job) => job.state === 'failed')
          }
        }
        out(response, () => {})
        if (failed) process.exit(1)
        return
      }

      const { sources, media } = services()
      const library: LibraryApi = await openLibrary(home, { create: true })
      const results: EnsureItemResult[] = []
      let failed = false
      for (const item of items) {
        try {
          const result = await ensureItem(item, {
            library,
            dryRun,
            pendingDownloads: [],
            start: async (started) => {
              const ref = parseReference(started.ref!.trim())
              const source = sources[ref.source === 'civitai-hash' ? 'civitai' : ref.source as SourceId]
              if (!source) throw new Error(`Source ${ref.source} is not available.`)
              const resolution = await source.resolve(ref, signal)
              const selected = resolveFileSelection(resolution, started.files, started.exclude) ?? (started.allowUnsafe ? resolution.selected : undefined)
              const record = await library.install(resolution, {
                files: selected, link: started.link, asFolder: started.asFolder, sources, media, progress: runProgress(), signal,
              })
              if (!json) console.log()
              if (started.sha256 && !record.files.some((f) => f.sha256 === started.sha256)) {
                throw new Error(`expected sha256 ${started.sha256} but the installed file(s) have ${record.files.map((f) => f.sha256).filter(Boolean).join(', ') || 'none'}`)
              }
              return { modelId: record.id }
            },
          })
          if (!json) console.log(ensureLine(result))
          results.push(result)
        } catch (error) {
          failed = true
          const message = error instanceof Error ? error.message : String(error)
          if (!json) console.log(`failed     ${item.link.view}/${item.link.folder}/${item.link.name}: ${message}`)
          results.push({ ref: item.ref, link: item.link, state: 'missing' })
        }
      }
      out({ items: results }, () => {})
      if (failed) process.exit(1)
      return
    }

    case 'ls': {
      const library = await openLibrary(home, { create: true })
      const page = await library.list({ kind: args.kind as never, family: args.family, q: args.q || rest.join(' ') || undefined, limit: 100000 })
      return out(page, () => {
        page.items.forEach((item) => console.log(summaryLine(item)))
        console.log(`${page.total} model(s)`)
      })
    }

    case 'show': {
      const library = await openLibrary(home, { create: true })
      const record = await library.get(rest[0])
      if (!record) throw new Error(`No model ${rest[0]}.`)
      return console.log(JSON.stringify(record, null, 2))
    }

    case 'rm': {
      const library = await openLibrary(home, { create: true })
      await library.remove(rest[0], { files: !args['keep-files'] })
      return console.log(`removed ${rest[0]}`)
    }

    case 'verify': {
      const library = await openLibrary(home, { create: true })
      const result = await library.verify('all', { progress: runProgress(), signal })
      if (!json) console.log()
      return out(result, () => console.log(`${result.ok.length} ok, ${result.failed.length} failed${result.failed.map((item) => `\n  ${item.id}: ${item.error}`).join('')}`))
    }

    case 'resync': {
      if (serverUrl) {
        const client = await remoteClient(home)
        if (args.all) {
          const job = await client.resyncAll()
          if (args['no-wait']) return out(job, () => console.log(`queued ${job.id}`))
          const done = await followJob(client, job.id)
          if (!json) console.log()
          if (done.state === 'failed') failJob(done)
          return out(done, () => console.log(`resynced ${done.modelIds.length} model(s)`))
        }
        if (!rest[0]) throw new Error('weightroom resync <id> | --all')
        const view = await client.resync(rest[0])
        return out(view, () => console.log(`resynced ${view.record.id} ${view.record.name}`))
      }

      const { sources, media } = services()
      const library: LibraryApi = await openLibrary(home, { create: true })
      if (args.all) {
        const page = await library.list({ limit: Number.MAX_SAFE_INTEGER })
        // a model made here (source 'local') or a bare URL has no remote to resync from
        const ids = page.items.filter((item) => item.source === 'civitai' || item.source === 'hf' || item.source === 'modelscope').map((item) => item.id)
        const failed: { id: string; error: string }[] = []
        for (const id of ids) {
          try {
            await library.resync(id, { sources, media, signal })
          } catch (error) {
            failed.push({ id, error: error instanceof Error ? error.message : String(error) })
          }
        }
        return out({ ok: ids.length - failed.length, failed }, () => console.log(`${ids.length - failed.length} ok, ${failed.length} failed${failed.map((item) => `\n  ${item.id}: ${item.error}`).join('')}`))
      }
      if (!rest[0]) throw new Error('weightroom resync <id> | --all')
      const record = await library.resync(rest[0], { sources, media, signal })
      return out(record, () => console.log(`resynced ${record.id} ${record.name}`))
    }

    case 'views': {
      const mode = args.mode as 'symlink' | 'hardlink' | undefined
      if (mode !== undefined && mode !== 'symlink' && mode !== 'hardlink') throw new Error('--mode must be symlink or hardlink.')
      const view = args.view as 'comfyui' | 'llm' | undefined
      if (view !== undefined && view !== 'comfyui' && view !== 'llm') throw new Error('--view must be comfyui or llm.')

      if (serverUrl) {
        const client = await remoteClient(home)
        const results = mode
          ? view
            ? await client.setViewMode(view, mode)
            : (await Promise.all((['comfyui', 'llm'] as const).map((v) => client.setViewMode(v, mode)))).flat()
          : await client.syncViews()
        return out(results, () => printViewResults(results, home))
      }

      const library: LibraryApi = await openLibrary(home, { create: true })
      const results = mode
        ? await library.setViewModes(view ? { [view]: mode } : { comfyui: mode, llm: mode })
        : await library.syncViews()
      return out(results, () => printViewResults(results, home))
    }

    case 'targets':
      return out(TARGETS, () => TARGETS.forEach((target) => console.log(`${target.id.padEnd(30)} ${target.label}`)))

    case 'plan': {
      const target = TARGETS.find((item) => item.id === rest[0])
      if (!target) throw new Error(`No target ${rest[0]}; see weightroom targets.`)
      const library = await openLibrary(home, { create: true })
      const page = await library.list({ limit: 100000 })
      const plan = planFor(target, page.items.map((item) => ({ id: item.id, name: item.name, kind: item.kind, family: item.family, format: item.format })))
      return out(plan, () => {
        console.log(`${target.label}: ${plan.ready ? 'ready' : 'missing pieces'}`)
        for (const role of plan.roles) console.log(`  ${role.installed.length ? '✓' : role.required ? '✗' : '·'} ${role.role}${role.required ? '' : ' (optional)'}: ${role.installed.map((item) => item.name).join(', ') || 'none'}`)
      })
    }

    default:
      console.error(`Unknown command "${command}".\n`)
      console.log(HELP)
      process.exit(2)
  }
}

try {
  await main()
} catch (error) {
  if (!json) console.log()
  console.error(`weightroom: ${error instanceof Error ? error.message : String(error)}`)
  process.exit(1)
}
