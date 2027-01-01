import { useQueryClient } from '@tanstack/react-query'
import { Gavel, LoaderCircle } from 'lucide-react'
import { useState } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { Button } from '~/components/ui/button'
import { useAction } from '~/lib/hooks/use-action'
import { Textarea } from '~/components/ui/textarea'
import type { SessionTask } from '~/plugins/image-edit/make/contracts/types'
import { submitLearnFeedback } from '~/plugins/image-edit/make/client/api'

/**
 * The inline card shown above the composer while a manual `learn` task waits on the user's feedback for its latest
 * attempt (`SessionTask.awaiting`, a learn task): a 0–10 score, what is right, what is wrong. Submitting lets the
 * task continue (the next attempt, or "learned" at target).
 */
export function LearnFeedbackCard({ sessionId, task, onSubmitted }: { sessionId: string; task: Extract<SessionTask, { kind: 'learn' }>; onSubmitted: () => void }) {
  const queryClient = useQueryClient()
  const [score, setScore] = useState(task.best?.score ?? 5)
  const [right, setRight] = useState('')
  const [wrong, setWrong] = useState('')
  const { run, busy, error } = useAction()
  if (!task.awaiting) return null
  function submit() {
    void run(async () => {
      await submitLearnFeedback({ data: { sessionId, imageId: task.awaiting!, feedback: { score, right, wrong } } })
      await queryClient.invalidateQueries({ queryKey: ['image-session', sessionId] })
      onSubmitted()
    })
  }
  return <div className="mb-2 rounded-lg border border-primary/30 bg-primary/5 p-3">
    <p className="flex items-center gap-1.5 text-small font-medium"><Gavel className="size-3.5 text-primary" />Learning "{task.skill}" · attempt {task.attempts} · target {task.target}</p>
    <p className="mt-0.5 text-[10px] text-muted-foreground">Score this attempt so the agent knows what helped and what to fix next.</p>
    <ErrorLine variant="inline" message={error} className="mt-1.5" />
    <div className="mt-2 flex items-center gap-2">
      <input type="range" aria-label="Your score for this attempt, 0 to 10" min={0} max={10} step={1} value={score} disabled={busy} onChange={(event) => setScore(Number(event.target.value))} className="flex-1" />
      <span className="w-10 shrink-0 text-right font-mono text-small tabular-nums">{score}/10</span>
    </div>
    <Textarea value={right} onChange={(event) => setRight(event.target.value)} disabled={busy} rows={1} placeholder="What's right about it" className="mt-2 min-h-8 resize-y text-small" />
    <Textarea value={wrong} onChange={(event) => setWrong(event.target.value)} disabled={busy} rows={1} placeholder="What's wrong about it" className="mt-1.5 min-h-8 resize-y text-small" />
    <div className="mt-2 flex justify-end"><Button size="xs" disabled={busy} onClick={submit}>{busy ? <LoaderCircle className="size-3 animate-spin" /> : null}Send feedback</Button></div>
  </div>
}
