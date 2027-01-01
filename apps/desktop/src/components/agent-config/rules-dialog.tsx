import { ArrowDown, ArrowUp, ListChecks, LoaderCircle, Plus, Trash2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { errorMessage } from '~/lib/format'
import { EmptyState } from '~/components/ui/empty-state'
import { Textarea } from '~/components/ui/textarea'
import { Modal } from '~/components/ui/modal'
import type { AgentConfigDialogProps, AgentRule } from './types'
import { uuidv7 } from '~/lib/ids'

/** The rules as an ordered list (highest priority first): edit, reorder, delete, add; the caller saves what `onChange` gives it. */
export function RulesList({ rules, disabled, onChange, placeholder = 'Add a rule, e.g. "never show the logo"' }: { rules: AgentRule[]; disabled: boolean; onChange: (rules: AgentRule[]) => void; placeholder?: string }) {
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
      ? <ul className="space-y-1.5">{rules.map((rule, index) => <li key={rule.id} className="flex items-start gap-1.5 rounded-md border border-border px-2 py-1.5">
        <span className="mt-1 w-4 shrink-0 text-right font-mono text-[10px] text-muted-foreground">{index + 1}</span>
        <Textarea defaultValue={rule.text} disabled={disabled} rows={1} aria-label={`Rule ${index + 1}`} className="min-h-7 flex-1 resize-y border-transparent bg-transparent px-1 text-small"
          onBlur={(event) => { const text = event.target.value.trim(); if (text && text !== rule.text) onChange(rules.map((item) => item.id === rule.id ? { ...item, text } : item)); else event.target.value = rule.text }} />
        <button type="button" aria-label="Move up" disabled={disabled || index === 0} onClick={() => move(index, index - 1)} className="grid size-6 place-items-center rounded hover:bg-accent disabled:opacity-30"><ArrowUp className="size-3.5" /></button>
        <button type="button" aria-label="Move down" disabled={disabled || index === rules.length - 1} onClick={() => move(index, index + 1)} className="grid size-6 place-items-center rounded hover:bg-accent disabled:opacity-30"><ArrowDown className="size-3.5" /></button>
        <button type="button" aria-label="Delete rule" disabled={disabled} onClick={() => onChange(rules.filter((item) => item.id !== rule.id))} className="grid size-6 place-items-center rounded text-muted-foreground hover:bg-accent hover:text-destructive"><Trash2 className="size-3.5" /></button>
      </li>)}</ul>
      : <EmptyState variant="inline" title="No rules yet." />}
    <div className="flex items-start gap-2">
      <Textarea value={draft} onChange={(event) => setDraft(event.target.value)} rows={1} placeholder={placeholder} className="min-h-8 flex-1 resize-y text-small"
        onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); add() } }} />
      <Button size="icon-sm" aria-label="Add rule" disabled={disabled || !draft.trim()} onClick={add}><Plus className="size-3.5" /></Button>
    </div>
    {rules.length ? <div className="flex justify-end"><Button size="xs" variant="ghost" className="text-destructive hover:bg-destructive/10 hover:text-destructive" disabled={disabled} onClick={() => onChange([])}>Clear all</Button></div> : null}
  </div>
}

/** Runs a rules save with a busy flag and an error line. */
export function useRulesSave(save: ((next: AgentRule[]) => Promise<unknown>) | undefined) {
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  return {
    saving, error,
    save: async (next: AgentRule[]) => {
      if (!save) return
      setSaving(true); setError(null)
      try { await save(next) } catch (cause) { setError(errorMessage(cause)) } finally { setSaving(false) }
    },
  }
}

/** /rules: the session's rules the agent follows every request, highest priority first. `children` replaces the editor (a plugin whose rules also inherit from elsewhere). */
export function RulesDialog({ options, open, onOpenChange, title = 'Rules', description = 'Shown to the agent every request, highest priority first.', children }: AgentConfigDialogProps & { title?: string; description?: string; children?: ReactNode }) {
  const own = useRulesSave(options.saveRules)
  return <Modal width="lg" open={open} onOpenChange={onOpenChange} icon={ListChecks} title={title} titleExtra={own.saving ? <LoaderCircle className="size-3.5 animate-spin text-muted-foreground" /> : null} description={description}>
    <ErrorLine variant="inline" message={own.error} />
    {children ?? (options.saveRules ? <RulesList rules={options.rules ?? []} disabled={own.saving} onChange={(next) => void own.save(next)} /> : <p className="text-small text-muted-foreground">This agent has no rules.</p>)}
  </Modal>
}
