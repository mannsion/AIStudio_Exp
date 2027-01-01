import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { GripVertical, LoaderCircle, Plus, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { EmptyState } from '~/components/ui/empty-state'
import { Button } from '~/components/ui/button'
import { useAction } from '~/lib/hooks/use-action'
import { Textarea } from '~/components/ui/textarea'
import { uuidv7 } from '~/lib/ids'
import { cn } from '~/lib/utils'
import type { InheritedRule, ScopeKey, ScopeView, SessionRule } from '~/plugins/image-edit/make/contracts/types'
import { saveScopeRules, scopeViewQuery } from '~/plugins/image-edit/make/client/api'

/**
 * A scope's image rules (a folder, a session): its own rules, edited here (reorder = priority), and the
 * rules it inherits, grouped by the level they come from, which it can hide for itself and restore. Every change saves the
 * scope's rules and hidden ids and puts the returned view in the cache, so the rest of the app sees it at once.
 */

export function RuleRow({ rule, index, count, disabled, onChange, onMove, onDelete }: { rule: SessionRule; index: number; count: number; disabled: boolean; onChange: (text: string) => void; onMove: (to: number) => void; onDelete: () => void }) {
  const [text, setText] = useState(rule.text)
  return <li className="flex items-start gap-2 rounded-md border border-border p-2">
    <GripVertical className="mt-1.5 size-3.5 shrink-0 text-muted-foreground" />
    <div className="flex shrink-0 flex-col">
      <button type="button" aria-label="Higher priority" title="Higher priority" disabled={disabled || index === 0} onClick={() => onMove(index - 1)} className="text-[10px] text-muted-foreground hover:text-foreground disabled:opacity-30">▲</button>
      <button type="button" aria-label="Lower priority" title="Lower priority" disabled={disabled || index === count - 1} onClick={() => onMove(index + 1)} className="text-[10px] text-muted-foreground hover:text-foreground disabled:opacity-30">▼</button>
    </div>
    <Textarea value={text} onChange={(event) => setText(event.target.value)} onBlur={() => { if (text.trim() && text !== rule.text) onChange(text.trim()) }} rows={1} className="min-h-8 flex-1 resize-y text-small" />
    <Button size="icon-sm" variant="ghost" aria-label="Delete rule" disabled={disabled} onClick={onDelete}><X className="size-3.5" /></Button>
  </li>
}

/** A list of rules of one scope (highest priority first) with an add field: the caller saves what `onChange` gives it. */
export function OwnRules({ rules, disabled, onChange }: { rules: SessionRule[]; disabled: boolean; onChange: (rules: SessionRule[]) => void }) {
  const [draft, setDraft] = useState('')
  function move(from: number, to: number) {
    if (to < 0 || to >= rules.length) return
    const next = [...rules]
    const [item] = next.splice(from, 1)
    next.splice(to, 0, item!)
    onChange(next)
  }
  function add() {
    const text = draft.trim()
    if (!text || disabled) return
    setDraft('')
    onChange([...rules, { id: uuidv7(), text }])
  }
  return <div className="space-y-2">
    {rules.length
      ? <ul className="space-y-1.5">{rules.map((rule, index) => <RuleRow key={rule.id} rule={rule} index={index} count={rules.length} disabled={disabled}
          onChange={(text) => onChange(rules.map((item) => item.id === rule.id ? { ...item, text } : item))}
          onMove={(to) => move(index, to)}
          onDelete={() => onChange(rules.filter((item) => item.id !== rule.id))} />)}</ul>
      : <EmptyState variant="inline" title="No rules of its own yet." />}
    <div className="flex items-start gap-2">
      <Textarea value={draft} onChange={(event) => setDraft(event.target.value)} rows={1} placeholder='Add a rule, e.g. "always keep hands out of frame"' className="min-h-8 flex-1 resize-y text-small"
        onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); add() } }} />
      <Button size="icon-sm" aria-label="Add rule" disabled={disabled || !draft.trim()} onClick={add}><Plus className="size-3.5" /></Button>
    </div>
    {rules.length ? <div className="flex justify-end"><Button size="xs" variant="ghost" className="text-destructive hover:bg-destructive/10 hover:text-destructive" disabled={disabled} onClick={() => onChange([])}>Clear all</Button></div> : null}
  </div>
}

/** Saves a scope's rules and hidden ids; its view goes to the cache, and whatever shows the scope's rules is refreshed. */
async function saveRules(queryClient: QueryClient, scope: ScopeKey, rules: SessionRule[], hidden: string[]) {
  const saved = await saveScopeRules({ data: { scope, rules, hidden } })
  queryClient.setQueryData(scopeViewQuery(scope).queryKey, saved)
  if (scope.kind === 'session') {
    void queryClient.invalidateQueries({ queryKey: ['image-session', scope.id] })
  } else {
    // a line's or folder's rules reach every session and folder below it, and the library document's revision moves
    void queryClient.invalidateQueries({ queryKey: ['image-scope'] })
    void queryClient.invalidateQueries({ queryKey: ['image-library'] })
  }
}

/** Inherited rules grouped by the level they come from, nearest first (the order the view gives them in). */
function groupInherited(rules: readonly InheritedRule[]) {
  const groups = new Map<string, { key: string; label: string; rules: InheritedRule[] }>()
  for (const rule of rules) {
    const key = `${rule.from.kind}:${rule.from.id}`
    const group = groups.get(key) ?? { key, label: rule.from.label, rules: [] }
    group.rules.push(rule)
    groups.set(key, group)
  }
  return [...groups.values()]
}

export function ScopeRulesEditor({ scope, view, compact = false }: { scope: ScopeKey; view: ScopeView; compact?: boolean }) {
  const queryClient = useQueryClient()
  const { run, busy: saving, error } = useAction()
  const own = view.rules.own
  const hidden = view.rules.hidden
  const groups = useMemo(() => groupInherited(view.rules.inherited), [view.rules.inherited])

  function save(rules: SessionRule[], hiddenIds: string[]) {
    return run(() => saveRules(queryClient, scope, rules, hiddenIds))
  }

  const toggle = (rule: InheritedRule) => void save(own, rule.hidden ? hidden.filter((id) => id !== rule.id) : [...hidden, rule.id])

  return <div className={cn(compact ? 'space-y-3' : 'space-y-4')}>
    <ErrorLine variant="inline" message={error} />
    <section aria-label="Own rules" className="space-y-2">
      <h3 className="flex items-center gap-2 text-small font-medium">Own rules{saving ? <LoaderCircle aria-label="Saving" className="size-3.5 animate-spin text-muted-foreground" /> : null}</h3>
      <OwnRules rules={own} disabled={saving} onChange={(next) => void save(next, hidden)} />
    </section>
    <section aria-label="Inherited rules" className="space-y-2 border-t border-border pt-3">
      <h3 className="text-small font-medium">Inherited</h3>
      {groups.length
        ? groups.map((group) => <div key={group.key} className="space-y-1">
            <p className="text-[11px] tracking-wide text-muted-foreground uppercase">{group.label}</p>
            <ul className="space-y-1">{group.rules.map((rule) => <li key={rule.id} className="flex items-start gap-2 rounded-md border border-border/60 px-2 py-1.5">
              <span className={cn('min-w-0 flex-1 text-small', rule.hidden && 'text-muted-foreground line-through opacity-60')}>{rule.text}</span>
              <Button size="xs" variant="ghost" disabled={saving} aria-label={`${rule.hidden ? 'Restore' : 'Hide here'} “${rule.text}”`} onClick={() => toggle(rule)}>{rule.hidden ? 'Restore' : 'Hide here'}</Button>
            </li>)}</ul>
          </div>)
        : <EmptyState variant="inline" title="Nothing inherited." />}
    </section>
  </div>
}
