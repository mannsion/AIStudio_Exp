/*
 * EntityText: prose with @-mentions of the World. While it is edited it is a plain textarea (the words are `@Name`); typing `@`
 * offers the World's names and "New character / object / place" for the name typed so far. When it is not edited every `@Name`
 * of the World shows as a chip and no braces are ever shown. Changes commit on blur or after a pause (useDraftText).
 * `MentionedText` is the read-only half: it also chips bare names, for the sentences the rules engine writes.
 */
import { Box, MapPin, Shirt, User } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { useDraftText } from '~/lib/hooks/use-draft'
import { cn } from '~/lib/utils'
import type { Entity, EntityKind } from '../../contracts/types'
import { useScriptsView, useScripts, useWorldFocus } from '../state/hooks'
import { EntityChip } from './entity-chip'

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/** One regex over every name of the World, longest first so "June Mae" wins over "June"; null when the World is empty. */
function namePattern(entities: readonly Entity[], withAt: boolean): RegExp | null {
  const names = entities.map((entity) => entity.name.trim()).filter(Boolean).sort((a, b) => b.length - a.length)
  if (names.length === 0) return null
  const body = names.map(escapeRegExp).join('|')
  return new RegExp(`${withAt ? '@' : '(?<![\\p{L}\\p{N}_])'}(${body})(?![\\p{L}\\p{N}_])`, 'giu')
}

/** The text cut into plain pieces and entity chips. `withAt`: only `@Name` counts (prose); else bare names do too (sentences). */
function useChipped(text: string, withAt: boolean): ReactNode[] {
  const { session } = useScripts()
  const [, setView] = useScriptsView()
  const [, setWorld] = useWorldFocus()
  const entities = session?.entities
  return useMemo(() => {
    if (!entities) return [text]
    const pattern = namePattern(entities, withAt)
    if (!pattern) return [text]
    const byName = new Map(entities.map((entity) => [entity.name.trim().toLowerCase(), entity]))
    const parts: ReactNode[] = []
    let last = 0
    for (const match of text.matchAll(pattern)) {
      const entity = byName.get(match[1].toLowerCase())
      if (!entity) continue
      if (match.index > last) parts.push(text.slice(last, match.index))
      // A chip click opens the World on that entity and must not start editing the text around it.
      parts.push(
        <span key={`${match.index}`} onClick={(event) => event.stopPropagation()}>
          <EntityChip entityId={entity.id} onOpen={() => { setWorld({ kind: entity.kind, entity: entity.id }); setView('world') }} />
        </span>,
      )
      last = match.index + match[0].length
    }
    if (last < text.length) parts.push(text.slice(last))
    return parts
  }, [text, entities, withAt, setView, setWorld])
}

/** Read-only text with every World name as a chip (names with or without a leading @). */
export function MentionedText({ text, className }: { text: string; className?: string }) {
  const parts = useChipped(text, false)
  return <span className={className}>{parts.map((part, index) => typeof part === 'string' ? <span key={index}>{part}</span> : part)}</span>
}

type Choice = { key: string; label: string; icon: ReactNode; pick: () => Promise<string> | string }

/** The `@word` the caret sits at the end of, if any: where it starts and the words typed after the @. */
function openMention(text: string, caret: number): { start: number; query: string } | null {
  const before = text.slice(0, caret)
  const start = before.lastIndexOf('@')
  if (start < 0) return null
  if (start > 0 && !/\s|[(["']/.test(before[start - 1])) return null
  const query = before.slice(start + 1)
  return query.length <= 40 && !query.includes('\n') ? { start, query } : null
}

const NEW_KINDS: { kind: EntityKind; label: string; icon: ReactNode }[] = [
  { kind: 'character', label: 'character', icon: <User className="size-3.5" /> },
  { kind: 'outfit', label: 'outfit', icon: <Shirt className="size-3.5" /> },
  { kind: 'object', label: 'object', icon: <Box className="size-3.5" /> },
  { kind: 'place', label: 'place', icon: <MapPin className="size-3.5" /> },
]

export function EntityText({ value, onCommit, placeholder, ariaLabel, rows = 3, className }: {
  value: string
  onCommit: (value: string) => void
  placeholder?: string
  ariaLabel: string
  rows?: number
  className?: string
}) {
  const { session, actions } = useScripts()
  const draft = useDraftText(value, onCommit, { delayMs: 500 })
  const [editing, setEditing] = useState(false)
  const [caret, setCaret] = useState(0)
  const [active, setActive] = useState(0)
  const [dismissed, setDismissed] = useState(false)
  const field = useRef<HTMLTextAreaElement>(null)
  const shown = useChipped(value, true)

  // The textarea grows with its words.
  useEffect(() => {
    const element = field.current
    if (!element) return
    element.style.height = 'auto'
    element.style.height = `${element.scrollHeight}px`
  }, [draft.value, editing])
  useEffect(() => { if (editing) field.current?.focus() }, [editing])

  const mention = editing && !dismissed ? openMention(draft.value, caret) : null
  const choices = useMemo<Choice[]>(() => {
    if (!mention || !session) return []
    const query = mention.query.trim().toLowerCase()
    const own = session.entities
      .filter((entity) => entity.name.toLowerCase().includes(query))
      .slice(0, 8)
      .map<Choice>((entity) => ({ key: entity.id, label: entity.name, icon: NEW_KINDS.find((item) => item.kind === entity.kind)?.icon, pick: () => entity.name }))
    const typed = mention.query.trim()
    const exists = session.entities.some((entity) => entity.name.toLowerCase() === typed.toLowerCase())
    if (!typed || exists) return own
    const created = NEW_KINDS.map<Choice>((item) => ({
      key: `new-${item.kind}`,
      label: `New ${item.label} “${typed}”…`,
      icon: item.icon,
      pick: async () => { await actions.change({ type: 'entity.add', entity: { kind: item.kind, name: typed } }); return typed },
    }))
    return [...own, ...created]
  }, [mention, session, actions])

  const choose = async (choice: Choice) => {
    if (!mention) return
    const name = await choice.pick()
    const text = draft.value
    const next = `${text.slice(0, mention.start)}@${name} ${text.slice(caret)}`
    draft.onChange(next)
    const position = mention.start + name.length + 2
    setCaret(position)
    setActive(0)
    requestAnimationFrame(() => field.current?.setSelectionRange(position, position))
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (choices.length === 0) return
    if (event.key === 'ArrowDown') { event.preventDefault(); setActive((active + 1) % choices.length) }
    else if (event.key === 'ArrowUp') { event.preventDefault(); setActive((active + choices.length - 1) % choices.length) }
    else if (event.key === 'Enter' || event.key === 'Tab') { event.preventDefault(); void choose(choices[Math.min(active, choices.length - 1)]) }
    else if (event.key === 'Escape') { event.preventDefault(); setDismissed(true) }
  }

  if (!editing) {
    return (
      <div
        role="textbox"
        aria-label={ariaLabel}
        tabIndex={0}
        onClick={() => setEditing(true)}
        onFocus={(event) => { if (event.target === event.currentTarget) setEditing(true) }}
        className={cn('min-h-8 cursor-text whitespace-pre-wrap rounded-md px-2 py-1 text-ui leading-relaxed outline-none hover:bg-muted/40 focus-visible:ring-2 focus-visible:ring-ring/40', className)}
      >
        {value ? shown.map((part, index) => typeof part === 'string' ? <span key={index}>{part}</span> : part) : <span className="text-muted-foreground">{placeholder}</span>}
      </div>
    )
  }

  return (
    <div className="relative">
      <textarea
        ref={field}
        aria-label={ariaLabel}
        rows={rows}
        placeholder={placeholder}
        value={draft.value}
        onChange={(event) => { draft.onChange(event.target.value); setCaret(event.target.selectionStart); setActive(0); setDismissed(false) }}
        onSelect={(event) => setCaret(event.currentTarget.selectionStart)}
        onKeyDown={onKeyDown}
        onFocus={draft.onFocus}
        onBlur={() => { draft.onBlur(); setEditing(false) }}
        className={cn('block w-full resize-none overflow-hidden rounded-md border border-input bg-background px-2 py-1 text-ui leading-relaxed outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/30', className)}
      />
      {choices.length > 0 ? (
        <ul role="listbox" aria-label="World names" className="absolute left-2 z-20 mt-1 max-h-56 w-64 overflow-y-auto rounded-md border border-border bg-popover p-1 text-ui shadow-md">
          {choices.map((choice, index) => (
            <li
              key={choice.key}
              role="option"
              aria-selected={index === active}
              // Mouse down must not blur the textarea, or the list would vanish before the click lands.
              onMouseDown={(event) => { event.preventDefault(); void choose(choice) }}
              onMouseEnter={() => setActive(index)}
              className={cn('flex cursor-pointer items-center gap-2 rounded px-2 py-1', index === active && 'bg-accent text-accent-foreground')}
            >
              <span className="text-muted-foreground">{choice.icon}</span>
              <span className="truncate">{choice.label}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}
