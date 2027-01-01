import type { Probe } from '~/components/bit'
import { ASK, record, type ToolEntry } from '~/components/bit/choreography'

/** What a held interaction on the scratch page was about, which picks Bit's question. */
export type Topic = 'setup' | 'rows' | 'words' | 'render' | 'takes' | 'stitch' | 'timeline' | 'fallback'

/** The topic of each kind of `data-scratch` id (the part before its colon; contracts/targets.ts and rows/targets.ts). */
const TOPICS: Record<string, Topic> = {
  header: 'setup', name: 'setup', mode: 'setup', config: 'setup', queue: 'setup',
  rows: 'rows', row: 'rows', 'row-first': 'rows', 'row-carry': 'rows', 'row-scene': 'rows', 'add-row': 'rows',
  'row-prompt': 'words', 'row-field': 'words', 'row-shot': 'words', 'row-line': 'words', 'row-sent': 'words', 'row-length': 'words', 'row-seed': 'words', 'row-details': 'words', cast: 'words',
  'row-render': 'render',
  'row-takes': 'takes', 'row-player': 'takes', take: 'takes', run: 'takes',
  stitch: 'stitch',
  timeline: 'timeline', segment: 'timeline',
}

/** Bit's question, in plain words, for each thing the user may reach for while he works. */
export const QUESTIONS: Record<Topic, string> = {
  setup: 'Bit is setting the string up — stop him and take over?',
  rows: 'Bit is working on the rows — stop him and take over?',
  words: 'Bit is writing a prompt — stop him and take over?',
  render: 'Bit is about to render — stop him and take over?',
  takes: 'Bit is working with the takes — stop him and take over?',
  stitch: 'Bit is stitching the string — stop him and take over?',
  timeline: 'Bit is looking over the string — stop him and take over?',
  fallback: 'Bit is working on the string — stop him and take over?',
}

/** The take number a running call names, null when it names none. */
function numberOf(entry: ToolEntry): number | null {
  const value = record(entry.input).take
  const number = typeof value === 'number' ? value : typeof value === 'string' ? Number.parseInt(value, 10) : NaN
  return Number.isInteger(number) && number > 0 ? number : null
}

/**
 * Bit's question for a held interaction. While a take renders it says so for what concerns the takes, the render buttons and
 * anything else the page holds ("Bit is rendering take 3 — stop him and take over?"); otherwise the question follows what was
 * touched. `calls` are the turn's tool calls.
 */
export function questionFor(topic: string, cue: { task?: boolean; calls: readonly ToolEntry[] }): string {
  const running = cue.calls.filter((entry) => entry.running && entry.name !== ASK)
  const work = running.find((entry) => entry.name === 'render_row' || entry.name === 'wait')
  const about = topic === 'takes' || topic === 'render' || topic === 'timeline' || topic === 'fallback'
  if (work && about) {
    const number = numberOf(work)
    return `Bit is rendering${number ? ` take ${number}` : ' a take'} — stop him and take over?`
  }
  return Object.hasOwn(QUESTIONS, topic) ? QUESTIONS[topic as Topic] : QUESTIONS.fallback
}

/** What a click on `element` concerns, from its closest `data-scratch` id; a key on the page has no topic of its own. */
export function topicOf(element: Probe | null, key?: string): Topic {
  if (key !== undefined || !element) return 'fallback'
  const kind = (element.closest('[data-scratch]')?.getAttribute('data-scratch') ?? '').split(':')[0]
  return Object.hasOwn(TOPICS, kind) ? TOPICS[kind] : 'fallback'
}
