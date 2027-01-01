import type { ComfyWorker, EngineCard, JobCardView, JobLaneView, JobWorkerView } from '../../contracts/jobs.ts'

/**
 * The ComfyUI pool: two containers that run the same work. Video (`comfyui-video` jobs) runs only on the
 * video worker (`comfyui-video` while it is turned on, else `comfyui`) and goes ahead of every waiting job. Any other
 * ComfyUI job (`comfyui`) gets its worker when one frees up, not when it is submitted: the video worker while it is free
 * and no video waits, else the other one. A job that runs is never moved or cut off, so a video waits at most for the one
 * job already on its card. Placement uses the workers' health as Conductor last saw it (`update`); a worker that is not up
 * gets nothing, and nothing here starts one (the app makes sure the service it needs runs before it submits). When the
 * worker turns from one kind of work to the other (pictures after video, video after pictures), the job is started with `clear` so
 * its executor frees the card first: H3 stays hot on the video card only until pictures need it.
 * A `comfyui` job may be pinned to one worker (Merge Exp keeps its merged models in one card's RAM): it runs only there,
 * a free worker takes the oldest waiting job it may run, and a pin to a worker that is not in the pool is ignored.
 * Engine jobs (one-shot containers, jobs/engine.ts) take a whole card: one waiting for a card holds back new work there, starts when the
 * job on that card's worker ends, and is told which workers to free first. Nothing else runs on that card until it exits.
 * Memory only.
 */

export type PoolKind = 'comfyui' | 'comfyui-video'

/** An enabled ComfyUI container: where Conductor reaches it, whether it is healthy and which GPU it sits on. */
export type PoolWorker = { id: ComfyWorker; url: string; up: boolean; card?: string | null }

/** A GPU of this box; `fast` is the strongest one. */
export type PoolCard = { id: string; name: string; fast: boolean }

type WaitingEngine = { id: string; card: Exclude<EngineCard, 'cpu'>; start: (card: PoolCard, free: string[]) => void }

type Waiting = { id: string; worker?: ComfyWorker; start: (worker: PoolWorker, clear: boolean) => void }

export type ComfyPool = ReturnType<typeof createComfyPool>

export function createComfyPool() {
  let workers: PoolWorker[] = []
  const lines: Record<PoolKind, Waiting[]> = { 'comfyui': [], 'comfyui-video': [] }
  /** What each worker runs now (set when it is placed, cleared by `finished`) and the kind it ran last. */
  const running = new Map<ComfyWorker, { id: string; kind: PoolKind }>()
  const last = new Map<ComfyWorker, PoolKind>()
  let cards: PoolCard[] = []
  const engines: WaitingEngine[] = []
  /** The engine job holding each card. */
  const holding = new Map<string, string>()
  let pumping = false
  let again = false

  const videoWorker = () => workers.find((worker) => worker.id === 'comfyui-video') ?? workers.find((worker) => worker.id === 'comfyui') ?? null

  /** Whether the worker may take the job: a pin counts only while its worker is in the pool, and never holds a video. */
  const mayRun = (item: Waiting, kind: PoolKind, worker: PoolWorker) =>
    kind === 'comfyui-video' || !item.worker || item.worker === worker.id || !workers.some((other) => other.id === item.worker)

  /** The oldest job of the line the worker may run, or -1. */
  const firstFor = (kind: PoolKind, worker: PoolWorker) => lines[kind].findIndex((item) => mayRun(item, kind, worker))

  function place(worker: PoolWorker, kind: PoolKind, index: number) {
    const next = lines[kind].splice(index, 1)[0]
    running.set(worker.id, { id: next.id, kind })
    // the card is freed whenever the kind of work on it changes: pictures leave their models behind and H3 needs all of it, and
    // H3 kept hot on the video card is ejected when pictures take that card while no video waits (the next video frees it again)
    const before = last.get(worker.id)
    const clear = before === undefined ? kind === 'comfyui-video' : before !== kind
    last.set(worker.id, kind)
    next.start(worker, clear)
  }

  const cardOf = (wanted: WaitingEngine['card']) => (wanted === 'fast' ? cards.find((card) => card.fast) : cards.find((card) => !card.fast)) ?? cards[0] ?? null

  /** Engine jobs in arrival order take the cards that hold no engine job and whose workers run nothing. */
  function placeEngines() {
    for (const item of [...engines]) {
      const card = cardOf(item.card)
      if (!card || holding.has(card.id)) continue
      const there = workers.filter((worker) => worker.card === card.id)
      if (there.some((worker) => running.has(worker.id))) continue
      engines.splice(engines.indexOf(item), 1)
      holding.set(card.id, item.id)
      // what ran there leaves with `free`, so the next job on these workers has nothing to clear
      for (const worker of there) last.delete(worker.id)
      item.start(card, there.filter((worker) => worker.up).map((worker) => worker.url))
    }
  }

  /** A card an engine job holds or waits for gives its workers nothing new. */
  const reserved = (cardId: string | null | undefined) => Boolean(cardId) && (holding.has(cardId!) || engines.some((item) => cardOf(item.card)?.id === cardId))

  function pump() {
    if (pumping) { again = true; return }
    pumping = true
    try {
      do {
        again = false
        placeEngines()
        const video = videoWorker()
        // the video worker first, so a job both could take goes there
        for (const worker of video ? [video, ...workers.filter((item) => item !== video)] : workers) {
          if (!worker.up || running.has(worker.id) || reserved(worker.card)) continue
          if (worker === video && lines['comfyui-video'].length) place(worker, 'comfyui-video', 0)
          else if (!(worker === video && lines['comfyui-video'].length)) {
            const index = firstFor('comfyui', worker)
            if (index >= 0) place(worker, 'comfyui', index)
          }
        }
      } while (again)
    } finally {
      pumping = false
    }
  }

  return {
    /** The enabled workers as Conductor sees them now (their order does not matter). */
    update(next: readonly PoolWorker[]) {
      workers = [...next]
      pump()
    },
    /** Waits for a worker (only `worker` when pinned); `start` runs when the job gets one (possibly at once). */
    enqueue(id: string, kind: PoolKind, start: Waiting['start'], worker?: ComfyWorker) {
      lines[kind].push({ id, start, ...worker && { worker } })
      pump()
    },
    /** The GPUs of this box (their ids as the workers' `card` names them). */
    cards(next: readonly PoolCard[]) {
      cards = [...next]
      pump()
    },
    /** Waits for a whole card; `start` runs once it is free, with the addresses of the workers on it, to free first. */
    enqueueEngine(id: string, card: WaitingEngine['card'], start: WaitingEngine['start']) {
      engines.push({ id, card, start })
      pump()
    },
    /** The engine job ended (any way): its card takes work again. */
    finishedEngine(id: string) {
      for (const [card, holder] of holding) if (holder === id) holding.delete(card)
      pump()
    },
    /** Takes a waiting job out of its line; false when it was not waiting. */
    withdraw(id: string): boolean {
      const engine = engines.findIndex((item) => item.id === id)
      if (engine >= 0) { engines.splice(engine, 1); pump(); return true }
      for (const line of Object.values(lines)) {
        const index = line.findIndex((item) => item.id === id)
        if (index >= 0) { line.splice(index, 1); return true }
      }
      return false
    },
    /** The worker's job ended (any way): it takes the next one. */
    finished(worker: ComfyWorker, id: string) {
      if (running.get(worker)?.id !== id) return
      running.delete(worker)
      pump()
    },
    /** Waiting job ids per kind, oldest first. */
    waiting: (kind: PoolKind): readonly string[] => lines[kind].map((item) => item.id),
    /** Engine jobs waiting for a card, oldest first. */
    waitingEngines: (): readonly string[] => engines.map((item) => item.id),
    /** How many engine jobs hold a card now. */
    holdingEngines: () => holding.size,
    /** The GPUs, the fast one first. */
    cardViews(): JobCardView[] {
      return [...cards].sort((a, b) => Number(b.fast) - Number(a.fast)).map((card) => ({
        id: card.id, name: card.name, fast: card.fast, running: holding.get(card.id) ?? null, queued: engines.filter((item) => cardOf(item.card)?.id === card.id).length,
      }))
    },
    lanes(): JobLaneView[] {
      const video = videoWorker()
      const count = (kind: PoolKind) => [...running.values()].filter((item) => item.kind === kind).length
      return [
        { lane: 'comfyui', capacity: workers.filter((worker) => worker.up).length, running: count('comfyui'), queued: lines['comfyui'].length },
        { lane: 'comfyui-video', capacity: video?.up ? 1 : 0, running: count('comfyui-video'), queued: lines['comfyui-video'].length },
      ]
    },
    /** The workers, the video worker first. */
    workers(): JobWorkerView[] {
      const video = videoWorker()
      return (video ? [video, ...workers.filter((item) => item !== video)] : workers)
        .map((worker) => ({ worker: worker.id, up: worker.up, video: worker === video, running: running.get(worker.id)?.kind ?? (worker.card && holding.has(worker.card) ? 'engine' as const : null) }))
    },
  }
}
