import { useQueryClient } from '@tanstack/react-query'
import { LoaderCircle, ScrollText } from 'lucide-react'
import { useEffect, useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { LoadingLine } from '~/components/ui/empty-state'
import { errorMessage } from '~/lib/format'
import { Textarea } from '~/components/ui/textarea'
import { Modal } from '~/components/ui/modal'
import { inspectorKey, type AgentConfigDialogProps, type AgentConfigOptions } from './types'
import { useAgentInspection } from './use-inspector'

/**
 * /sysprompt: the rendered agent Instructions (shipped), and this session's own override (if any). Saving replaces
 * it for this session only; Reset restores the shipped Instructions. Core behavior (the tool loop, State) is
 * unaffected: only the Instructions text changes.
 */
function Body({ options }: { options: AgentConfigOptions }) {
  const queryClient = useQueryClient()
  const inspector = useAgentInspection(options)
  const [text, setText] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { if (inspector.data) setText(inspector.data.systemPrompt.override ?? inspector.data.systemPrompt.shipped) }, [inspector.data])
  if (!inspector.data) return inspector.isError ? <ErrorLine variant="inline" message={errorMessage(inspector.error)} /> : <LoadingLine what="the agent" className="text-small" />
  const { systemPrompt } = inspector.data
  const overridden = systemPrompt.override !== null
  async function save(next: string | undefined) {
    if (!options.saveOverrides) return
    setSaving(true); setError(null)
    try {
      await options.saveOverrides({ ...options.overrides, systemPrompt: next })
      await queryClient.invalidateQueries({ queryKey: inspectorKey(options) })
    } catch (cause) { setError(errorMessage(cause)) }
    finally { setSaving(false) }
  }
  return <div className="space-y-2">
    <ErrorLine variant="inline" message={error} />
    <p className="text-[10px] text-muted-foreground">{overridden ? 'This session overrides the shipped instructions.' : 'Using the shipped instructions.'}</p>
    <Textarea value={text} onChange={(event) => setText(event.target.value)} rows={14} className="min-h-56 resize-y font-mono text-[11px]" />
    <div className="flex justify-end gap-1.5">
      <Button size="xs" variant="ghost" disabled={saving || !overridden} onClick={() => void save(undefined)}>Reset to shipped</Button>
      <Button size="xs" disabled={saving || text === (systemPrompt.override ?? systemPrompt.shipped)} onClick={() => void save(text)}>{saving ? <LoaderCircle className="size-3 animate-spin" /> : null}Save for this session</Button>
    </div>
  </div>
}

export function SyspromptDialog({ options, open, onOpenChange }: AgentConfigDialogProps) {
  return <Modal width="lg" open={open} onOpenChange={onOpenChange} icon={ScrollText} title="System prompt" description="Overrides the rendered Instructions for this session only.">
    {options.subjectId ? <Body options={options} /> : null}
  </Modal>
}
