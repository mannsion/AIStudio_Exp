import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { ListChecks, LoaderCircle } from 'lucide-react'
import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'
import { Modal } from '~/components/ui/modal'
import { ErrorLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { useAction } from '~/lib/hooks/use-action'
import { uuidv7 } from '~/lib/ids'
import type { SessionRule } from '~/plugins/image-edit/make/contracts/types'
import { saveSessionRules, scopeViewQuery } from '~/plugins/image-edit/make/client/api'
import { useScopeView } from '~/plugins/image-edit/make/client/library/hooks'
import { ScopeRulesEditor } from '~/plugins/image-edit/make/client/library/scope-rules-editor'
import { useImageSession } from '~/plugins/image-edit/make/client/state/session-context'

/**
 * /rule add <text>, /rules (the session's own rules: edit, reorder = priority, delete; the rules it inherits from its folders,
 * which it can hide), /rules clear: the image rules the agent follows every request, highest priority first, and the rater checks.
 */

/** Saves the session's own rules (its hidden list untouched) and refreshes the scope view that shows them. */
async function saveOwnRules(queryClient: QueryClient, sessionId: string, rules: SessionRule[]) {
  queryClient.setQueryData(['image-session', sessionId], await saveSessionRules({ data: { sessionId, rules } }))
  void queryClient.invalidateQueries({ queryKey: scopeViewQuery({ kind: 'session', id: sessionId }).queryKey })
}

function useOwnSessionRules(sessionId: string) {
  const queryClient = useQueryClient()
  const { run, busy, error } = useAction()
  const save = (next: SessionRule[]) => run(() => saveOwnRules(queryClient, sessionId, next))
  return { saving: busy, error, save }
}

function RulesDialog({ open, onOpenChange }: { profileId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  const { session } = useImageSession()
  const sessionId = session?.id ?? ''
  const view = useScopeView(session ? { kind: 'session', id: sessionId } : null)
  const own = useOwnSessionRules(sessionId)
  return <Modal open={open} onOpenChange={onOpenChange} icon={ListChecks} title="Image rules" titleExtra={own.saving ? <LoaderCircle className="size-3.5 animate-spin text-muted-foreground" /> : null} width="lg"
    description="Shown to the agent every request, highest priority first, and checked by the rater.">
    <ErrorLine variant="inline" message={own.error} />
    {!session ? null
      : view.data ? <ScopeRulesEditor scope={{ kind: 'session', id: sessionId }} view={view.data} />
      : view.error ? <ErrorLine variant="inline" message={errorMessage(view.error)} /> : <LoadingLine what="the rules" />}
  </Modal>
}

/** Under the model chip: the rules that apply, own and inherited, at a glance; clicking opens /rules. */
function RulesStatus({ onOpen }: { profileId: string; onOpen: () => void }) {
  const { session } = useImageSession()
  const view = useScopeView(session ? { kind: 'session', id: session.id } : null)
  // the effective rules, own first, then inherited; the session's own while the view loads
  const effective = view.data ? view.data.rules.effective : (session?.rules ?? []).map((rule) => ({ ...rule, from: null }))
  const ownCount = view.data ? view.data.rules.own.length : session?.rules?.length ?? 0
  const inheritedCount = effective.length - ownCount
  const summary = effective.length
    ? `${ownCount} own, ${inheritedCount} inherited: ${effective.map((rule) => rule.text).join(' · ')}`
    : 'none'
  const tooltip = effective.length
    ? effective.map((rule, index) => `${index + 1}. ${rule.text}${rule.from ? ` (from ${rule.from.label})` : ''}`).join('\n')
    : 'Rules every image follows. Type /rule add … to add one.'
  return <button type="button" onClick={onOpen} title={tooltip} className="flex w-full items-center gap-2 border-b border-border px-3 py-1.5 text-left text-small hover:bg-muted/50">
    <ListChecks className="size-3.5 shrink-0 text-muted-foreground" />
    <span className="min-w-0 flex-1 truncate text-muted-foreground">Rules · {summary}</span>
    <span className="shrink-0 font-mono text-[10px] text-primary">/rules</span>
  </button>
}

/** `/rules` opens the dialog; `/rules clear` clears the session's own rules (inherited ones stay) without opening it. */
export function createRulesCommand(sessionId: string, queryClient: QueryClient): AgentPanelCommand {
  return {
    name: 'rules', description: 'This session\'s image rules, highest priority first; "/rules clear" removes its own',
    Dialog: RulesDialog,
    Status: RulesStatus,
    run: (args) => {
      if (args.trim().toLowerCase() !== 'clear') return 'dialog'
      return saveOwnRules(queryClient, sessionId, [])
    },
  }
}

/** `/rule add <text>` adds one rule at the end (lowest priority) without opening the dialog. */
export function createRuleCommand(sessionId: string, queryClient: QueryClient): AgentPanelCommand {
  return {
    name: 'rule', description: 'Add one image rule: "/rule add always keep hands out of frame"',
    run: (args) => {
      const match = /^add\s+(.+)$/is.exec(args.trim())
      const text = match?.[1]?.trim()
      // anything but "add <text>" puts the command's form in the composer to finish (it has no dialog of its own)
      if (!text) return { prefill: '/rule add ' }
      return (async () => {
        const session = queryClient.getQueryData<{ rules?: SessionRule[] }>(['image-session', sessionId])
        await saveOwnRules(queryClient, sessionId, [...(session?.rules ?? []), { id: uuidv7(), text }])
      })()
    },
  }
}
