import type { Beat } from '~/components/bit'
import type { ForgeMode, ForgeRenderSummary, RackLora } from '~/plugins/model-studio/contracts/types'

/** The part of the session state the view shows that Bit acts on. */
export type ForgeStaged = {
  rack: RackLora[]
  mode: ForgeMode
  renders: ForgeRenderSummary[]
  /** the render id of the explore task's best, null for none */
  best: string | null
  /** draft ids */
  drafts: string[]
}

/** A part of a session change Bit performs (the shared module's `Beat`), one of the kinds below. */
export type ForgeBeat = Omit<Beat<ForgeStaged>, 'kind'> & (
  | { kind: 'lora-added'; sha: string; name: string; strength: number; index: number }
  | { kind: 'lora-removed'; sha: string; name: string }
  | { kind: 'strength-changed'; sha: string; name: string; from: number; to: number }
  | { kind: 'lora-muted'; sha: string; name: string; muted: boolean }
  | { kind: 'lora-blocks'; sha: string; name: string }
  | { kind: 'lora-components'; sha: string; name: string }
  | { kind: 'mode-changed'; mode: ForgeMode }
  | { kind: 'render-queued'; ids: string[] }
  | { kind: 'render-finished'; render: string }
  | { kind: 'render-scored'; render: string; score: number }
  | { kind: 'render-failed'; render: string }
  | { kind: 'best-changed'; render: string }
  /** a change with nothing to act out (a deletion, a reorder, a label): it lands as soon as the beats before it did */
  | { kind: 'sync' }
  | { kind: 'draft-added'; draft: string }
)

/** The key a LoRA is identified by (as `session/colors.ts` `loraKey`): its sha256, else its loader name. */
export const keyOf = (lora: Pick<RackLora, 'sha256' | 'lora'>): string => lora.sha256 || lora.lora

const same = (a: unknown, b: unknown): boolean => a === b || JSON.stringify(a) === JSON.stringify(b)

function mapRack(shown: ForgeStaged, sha: string, change: (lora: RackLora) => RackLora): ForgeStaged {
  if (!shown.rack.some((item) => keyOf(item) === sha)) return shown
  return { ...shown, rack: shown.rack.map((item) => keyOf(item) === sha ? change(item) : item) }
}

function diffRack(a: RackLora[], b: RackLora[]): ForgeBeat[] {
  if (a === b) return []
  const beats: ForgeBeat[] = []
  const before = new Map(a.map((item) => [keyOf(item), item]))
  const after = new Map(b.map((item) => [keyOf(item), item]))
  for (const [sha, item] of before) {
    if (after.has(sha)) continue
    beats.push({ id: `rack-:${sha}`, kind: 'lora-removed', sha, name: item.name, budgetMs: 0, commit: (shown) => ({ ...shown, rack: shown.rack.filter((entry) => keyOf(entry) !== sha) }) })
  }
  b.forEach((item, index) => {
    const sha = keyOf(item)
    const old = before.get(sha)
    if (!old) {
      beats.push({
        id: `rack+:${sha}`, kind: 'lora-added', sha, name: item.name, strength: item.strength, index, budgetMs: 0,
        commit: (shown) => shown.rack.some((entry) => keyOf(entry) === sha) ? shown : { ...shown, rack: [...shown.rack.slice(0, index), item, ...shown.rack.slice(index)] },
      })
      return
    }
    const name = item.name
    if (old.strength !== item.strength) {
      const from = old.strength, to = item.strength
      beats.push({
        id: `rack~strength:${sha}`, kind: 'strength-changed', sha, name, from, to, budgetMs: 1500,
        commit: (shown, progress = 1) => mapRack(shown, sha, (lora) => ({ ...lora, strength: progress >= 1 ? to : Math.round((from + (to - from) * progress) * 100) / 100 })),
      })
    }
    if (old.muted !== item.muted) {
      const muted = item.muted
      beats.push({ id: `rack~mute:${sha}`, kind: 'lora-muted', sha, name, muted, budgetMs: 0, commit: (shown) => mapRack(shown, sha, (lora) => ({ ...lora, muted })) })
    }
    if (!same(old.blocks, item.blocks)) {
      const blocks = item.blocks
      beats.push({ id: `rack~blocks:${sha}`, kind: 'lora-blocks', sha, name, budgetMs: 800, commit: (shown) => mapRack(shown, sha, (lora) => ({ ...lora, blocks })) })
    }
    if (!same(old.components, item.components)) {
      const components = item.components
      beats.push({ id: `rack~components:${sha}`, kind: 'lora-components', sha, name, budgetMs: 0, commit: (shown) => mapRack(shown, sha, (lora) => ({ ...lora, components })) })
    }
  })
  const order = b.map(keyOf).filter((sha) => before.has(sha))
  const was = a.map(keyOf).filter((sha) => after.has(sha))
  if (!same(order, was)) {
    const wanted = b.map(keyOf)
    beats.push({
      id: 'rack:order', kind: 'sync', budgetMs: 0,
      commit: (shown) => {
        const rank = (item: RackLora) => { const at = wanted.indexOf(keyOf(item)); return at < 0 ? Infinity : at }
        return { ...shown, rack: [...shown.rack].sort((x, y) => rank(x) - rank(y)) }
      },
    })
  }
  return beats
}

/** Fields of a render that carry no beat of their own. */
const OTHER = ['label', 'tags', 'traced', 'features', 'loras', 'error', 'createdAt'] as const

/** A new render as its tile first shows: waiting in the queue, without a picture or a score. */
const queuedView = (render: ForgeRenderSummary): ForgeRenderSummary =>
  ({ ...render, status: render.status === 'running' ? 'running' : 'queued', image: null, concept: null, traced: false, features: 0, error: null })

function putRender(shown: ForgeStaged, render: ForgeRenderSummary, change: (current: ForgeRenderSummary) => ForgeRenderSummary): ForgeStaged {
  if (!shown.renders.some((item) => item.id === render.id)) return shown
  return { ...shown, renders: shown.renders.map((item) => item.id === render.id ? change(item) : item) }
}

function diffRenders(a: ForgeRenderSummary[], b: ForgeRenderSummary[]): ForgeBeat[] {
  if (a === b) return []
  const beats: ForgeBeat[] = []
  const before = new Map(a.map((item) => [item.id, item]))
  const after = new Set(b.map((item) => item.id))
  const fresh = b.filter((item) => !before.has(item.id))
  if (fresh.length) {
    beats.push({
      id: `render+:${fresh.map((item) => item.id).join(',')}`, kind: 'render-queued', ids: fresh.map((item) => item.id), budgetMs: 0,
      commit: (shown) => {
        const known = new Set(shown.renders.map((item) => item.id))
        const add = fresh.filter((item) => !known.has(item.id)).map(queuedView)
        return add.length ? { ...shown, renders: [...shown.renders, ...add] } : shown
      },
    })
  }
  for (const item of a) {
    if (after.has(item.id)) continue
    beats.push({ id: `render-:${item.id}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, renders: shown.renders.filter((entry) => entry.id !== item.id) }) })
  }
  for (const render of b) {
    // `now` is what the tile shows once the beats before this one have landed
    let now = before.get(render.id) ?? queuedView(render)
    if (now.status !== 'complete' && render.status === 'complete') {
      beats.push({ id: `render=:${render.id}`, kind: 'render-finished', render: render.id, budgetMs: 800, commit: (shown) => putRender(shown, render, (current) => ({ ...current, status: 'complete', image: render.image })) })
      now = { ...now, status: 'complete', image: render.image }
    } else if (now.status !== render.status && (render.status === 'failed' || render.status === 'cancelled')) {
      beats.push({ id: `render!:${render.id}`, kind: 'render-failed', render: render.id, budgetMs: 800, commit: (shown) => putRender(shown, render, (current) => ({ ...current, status: render.status, error: render.error ?? null })) })
      now = { ...now, status: render.status, error: render.error ?? null }
    }
    if (now.concept === null && render.concept !== null) {
      const score = render.concept
      beats.push({ id: `render*:${render.id}`, kind: 'render-scored', render: render.id, score, budgetMs: 3500, commit: (shown) => putRender(shown, render, (current) => ({ ...current, concept: score })) })
      now = { ...now, concept: score }
    } else if (now.concept !== render.concept) {
      const concept = render.concept
      beats.push({ id: `render~score:${render.id}`, kind: 'sync', budgetMs: 0, commit: (shown) => putRender(shown, render, (current) => ({ ...current, concept })) })
      now = { ...now, concept }
    }
    const running = render.status === 'queued' || render.status === 'running'
    if (OTHER.some((field) => !same(now[field] ?? null, render[field] ?? null)) || (running && now.status !== render.status)) {
      beats.push({
        id: `render~:${render.id}`, kind: 'sync', budgetMs: 0,
        commit: (shown) => putRender(shown, render, (current) => {
          const next = { ...current }
          for (const field of OTHER) (next as Record<string, unknown>)[field] = render[field]
          if (running) next.status = render.status
          return next
        }),
      })
    }
  }
  return beats
}

/** What changed from `a` (what the view shows, plus the beats still to land) to `b` (the live state), as beats in the order Bit performs them. */
export function diffForge(a: ForgeStaged, b: ForgeStaged): ForgeBeat[] {
  const beats = diffRack(a.rack, b.rack)
  if (a.mode !== b.mode) {
    const mode = b.mode
    beats.push({ id: `mode:${mode}`, kind: 'mode-changed', mode, budgetMs: 0, commit: (shown) => ({ ...shown, mode }) })
  }
  beats.push(...diffRenders(a.renders, b.renders))
  if (a.best !== b.best) {
    const render = b.best
    beats.push(render
      ? { id: `best:${render}`, kind: 'best-changed', render, budgetMs: 1200, commit: (shown) => ({ ...shown, best: render }) }
      : { id: 'best:none', kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, best: null }) })
  }
  if (a.drafts !== b.drafts) {
    for (const draft of b.drafts) {
      if (a.drafts.includes(draft)) continue
      beats.push({ id: `draft+:${draft}`, kind: 'draft-added', draft, budgetMs: 1200, commit: (shown) => shown.drafts.includes(draft) ? shown : { ...shown, drafts: [...shown.drafts, draft] } })
    }
    for (const draft of a.drafts) {
      if (b.drafts.includes(draft)) continue
      beats.push({ id: `draft-:${draft}`, kind: 'sync', budgetMs: 0, commit: (shown) => ({ ...shown, drafts: shown.drafts.filter((id) => id !== draft) }) })
    }
  }
  return beats
}
