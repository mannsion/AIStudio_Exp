import type { Probe } from '~/components/bit'

/** What a held interaction on the session view was about, which picks Bit's question. */
export type Topic = 'rack' | 'shelf' | 'concept' | 'run' | 'delete' | 'job' | 'render' | 'fallback'

/** Bit's questions when the user reaches for the locked session view. */
export const QUESTIONS = {
  /** while a search (explore or mining) runs: what the change would spoil */
  search: {
    rack: 'Careful — I\'m comparing LoRAs on this rack right now. Changing it would spoil the test. Want me to stop and hand it over?',
    shelf: 'I\'m picking LoRAs for the next trial from here. Want me to stop so you can take over?',
    concept: 'Every trial renders this exact prompt and setup, so changing it mid-run would make the scores meaningless. Should I stop so you can edit it?',
    delete: 'That render is one of my results — deleting it now would lose part of the search. Stop me first?',
  },
  ask: {
    rack: 'I\'m working on this rack right now. Want me to stop so you can take over?',
    shelf: 'I\'m using the shelf right now. Want me to stop so you can take over?',
    concept: 'I\'m rendering with this concept and setup right now. Should I stop so you can edit them?',
    run: 'I\'ve already got the render queue going. Want me to stop so you can run your own?',
    delete: 'I\'m still working with these renders — deleting one now could break what I\'m doing. Stop me first?',
    job: 'I\'m in the middle of something that uses the same queue. Want me to stop and give it back to you?',
    render: 'I\'m using these renders right now — want me to stop so you can look around freely?',
    fallback: 'I\'m working here right now. Do you want me to stop and give it back to you?',
  },
} as const

/** Bit's question for a held interaction; `searching` is whether a search (explore, mining) is under way. */
export function questionFor(topic: string, searching: boolean): string {
  const search: Record<string, string> = QUESTIONS.search, ask: Record<string, string> = QUESTIONS.ask
  return (searching ? search[topic] : undefined) ?? ask[topic] ?? QUESTIONS.ask.fallback
}

const JOB_WORDS = /\b(trace|dissect|forge|signature|hunt|find|mine|mining|ablate|attribute|only these|without these|use this rack)\b/i

/** What a click on `element` (or a keypress `key`) concerns, from its closest `data-forge` id, its role and its words. */
export function topicOf(element: Probe | null, key?: string): Topic {
  if (key !== undefined) {
    if (/^(ArrowUp|ArrowDown)$/.test(key)) return 'rack'
    if (/^[rR]$/.test(key)) return 'run'
    if (/^[tT]$/.test(key)) return 'job'
    return 'fallback'
  }
  if (!element) return 'fallback'
  if (element.closest('button[aria-label^="Delete"]')) return 'delete'
  const id = element.closest('[data-forge]')?.getAttribute('data-forge') ?? ''
  if (id === 'rack' || id.startsWith('rack:')) return 'rack'
  if (id === 'shelf' || id.startsWith('shelf:')) return 'shelf'
  if (id === 'concept' || id === 'setup') return 'concept'
  if (id === 'run' || id === 'stop') return 'run'
  if (id === 'stream' || id.startsWith('render:')) return 'render'
  if (id === 'forge' || id === 'hunt' || id === 'trace' || id.startsWith('signature:')) return 'job'
  const button = element.closest('button')
  const words = `${button?.getAttribute('aria-label') ?? ''} ${button?.textContent ?? ''}`
  if (button && JOB_WORDS.test(words)) return 'job'
  return 'fallback'
}
