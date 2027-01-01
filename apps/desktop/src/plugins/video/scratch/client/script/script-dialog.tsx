import { type QueryClient, useQueryClient } from '@tanstack/react-query'
import { ScrollText, Send } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import type { AgentPanelCommand } from '~/components/agent-chat/agent-panel'
import { markUserEdit } from '~/components/bit'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { Textarea } from '~/components/ui/textarea'
import { agentConversationQuery, agentLiveStateQuery, sendAgentMessage } from '~/lib/agents/api'
import { errorMessage, plural } from '~/lib/format'
import { timeMark } from '~/lib/video/h3-prompt'
import type { ScratchScript, ScratchView, ScriptRow } from '../../contracts/types'
import { rowLength, rowsWords, scriptProgress, type ScriptLayout } from '../../domain/script'
import { wardrobeRows } from '../../domain/wardrobe'
import { VIDEO_PROFILE, useCurrentScratchId, useScratchPart } from '../agent/scratch-session'
import { applyScratchScript, scratchViewQuery } from '../api'

/**
 * The string's script (`session.script`): the story Bit's script writer wrote for the whole string, row by row (its beat and what
 * causes it, where it opens and ends, who is seen, what happens and what is said, its sound), with the problems its checks kept.
 * "Ask Bit" sends him the request (his writer writes or revises it); Lay out writes it into the rows, as his apply_script does.
 * The toolbar's Script button and the dock's /script open it.
 */

/** Asks Bit for a script, or a change to the one there is: a message in his conversation, which his script writer answers. */
export async function askForScript(queryClient: QueryClient, sessionId: string, text: string, change: boolean) {
  await sendAgentMessage({ data: { profileId: VIDEO_PROFILE, subjectId: sessionId, message: `${change ? 'Change the script' : 'Write the script'}: ${text.trim()}` } })
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: agentConversationQuery(VIDEO_PROFILE, sessionId).queryKey }),
    queryClient.invalidateQueries({ queryKey: agentLiveStateQuery(VIDEO_PROFILE, sessionId).queryKey }),
  ])
}

/** Asks Bit to have the rest of the script written and laid out: the rows planned and not written yet. */
async function continueScript(queryClient: QueryClient, sessionId: string, left: readonly number[]) {
  await sendAgentMessage({ data: { profileId: VIDEO_PROFILE, subjectId: sessionId, message: `Continue the script: have rows ${rowsWords(left)} written, then lay it out on the rows.` } })
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: agentConversationQuery(VIDEO_PROFILE, sessionId).queryKey }),
    queryClient.invalidateQueries({ queryKey: agentLiveStateQuery(VIDEO_PROFILE, sessionId).queryKey }),
  ])
}

const selectScript = (view: ScratchView | null) => view?.session.script ?? null
/** Which rows of the string have words of their own (laying a script out rewrites them). */
const selectWritten = (view: ScratchView | null) => view?.session.rows.map((row) => row.words.raw !== null || row.words.shots.some((shot) => shot.text.trim())) ?? []
const selectCast = (view: ScratchView | null) => view?.session.cast ?? []

/** "rows 1, 2 and 4" */
function rowList(numbers: readonly number[]): string {
  if (numbers.length === 1) return `row ${numbers[0]}`
  return `rows ${numbers.slice(0, -1).join(', ')} and ${numbers.at(-1)}`
}

/** What laying out did, in one line. */
function layoutLine(layout: ScriptLayout): string {
  const parts = [
    layout.wrote.length ? `wrote ${rowList(layout.wrote)}` : 'every row already had the script\'s words',
    layout.added.length ? `added ${plural(layout.added.length, 'row')}` : '',
    layout.removed ? `removed ${plural(layout.removed, 'empty row')} past the script` : '',
    layout.kept.length ? `kept ${rowList(layout.kept)} as ${layout.kept.length === 1 ? 'it is' : 'they are'}` : '',
    layout.planned.length ? `gave rows ${rowsWords(layout.planned)} their beat (not written yet)` : '',
  ].filter(Boolean)
  const after = [
    layout.renderAgain.length ? `${rowList(layout.renderAgain).replace(/^r/, 'R')} ${layout.renderAgain.length === 1 ? 'has takes' : 'have takes'} from the old words: render ${layout.renderAgain.length === 1 ? 'it' : 'them'} again from the top down.` : '',
    layout.left.length ? `${rowList(layout.left).replace(/^r/, 'R')} ${layout.left.length === 1 ? 'is' : 'are'} past the script but ${layout.left.length === 1 ? 'has' : 'have'} takes, so ${layout.left.length === 1 ? 'it stays' : 'they stay'}.` : '',
  ].filter(Boolean)
  return [`Laid out: ${parts.join(', ')}.`, ...after].join(' ')
}

/** One row of the script: its beat, length and cause, then where it opens, what happens in order, what comes off or goes on, where it ends, who is seen and its sound. */
function ScriptRowCard({ row, number, nameOf, seconds }: { row: ScriptRow; number: number; nameOf: (id: string) => string; seconds: { value: number; stated: boolean } | null }) {
  if (!row.keep && !row.written) {
    return <li className="flex items-baseline gap-2 rounded-md border border-dashed border-sky-500/40 px-3 py-2">
      <span className="w-12 shrink-0 text-[11px] font-semibold text-muted-foreground tabular-nums">Row {number}</span>
      <p className="min-w-0 flex-1 text-ui">{row.beat.trim() || <span className="text-muted-foreground italic">no beat</span>}</p>
      <span className="shrink-0 text-[11px] text-sky-700 dark:text-sky-300" title="Planned: its beat is set, its words are not written yet">not written yet</span>
    </li>
  }
  if (row.keep) {
    return <li className="rounded-md border border-dashed border-border px-3 py-2 text-small text-muted-foreground">
      <span className="font-semibold text-foreground">Row {number}</span> stays as it is (its takes are kept){row.beat.trim() ? `: ${row.beat}` : '.'}
    </li>
  }
  const field = (label: string, title: string, value: string, className?: string) => value.trim()
    ? <><dt className="pt-px text-[11px] text-muted-foreground" title={title}>{label}</dt><dd className={className}>{value}</dd></>
    : null
  return <li className="space-y-1.5 rounded-md border border-border bg-card px-3 py-2">
    <div className="flex items-baseline gap-2">
      <span className="w-12 shrink-0 text-[11px] font-semibold text-muted-foreground tabular-nums">Row {number}</span>
      <p className="min-w-0 flex-1 text-ui font-semibold">{row.beat.trim() || <span className="font-normal text-muted-foreground italic">no beat</span>}</p>
      {number > 1 && row.newScene ? <Badge tone="muted" title="It opens a new scene: it continues nothing and joins the row above with a cut">new scene</Badge> : null}
      {seconds ? <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums" title={seconds.stated ? 'The length the script writer gave it' : 'What its events take at natural speed'}>{Number(seconds.value.toFixed(2))} s</span> : null}
    </div>
    <dl className="grid grid-cols-[3rem_1fr] gap-x-2 gap-y-1 pl-14 text-small">
      {field('Because', 'What in the row before makes this happen', row.cause, 'text-muted-foreground')}
      {field('Opens', 'Where everyone is at its first frame', row.opens)}
      {row.events.length ? <>
        <dt className="pt-px text-[11px] text-muted-foreground" title="What happens, in playback order: actions, lines and cuts">Then</dt>
        <dd><ol className="space-y-0.5 border-l-2 border-orange-500/40 pl-2">
          {row.events.map((event, at) => <li key={at}>
            {event.kind === 'action' ? event.text
              : event.kind === 'cut' ? <span className="text-orange-800 dark:text-orange-300">Cut at {timeMark(event.at)} to {event.text}</span>
              : <span><span className="font-semibold text-sky-700 dark:text-sky-300">{nameOf(event.speaker)}</span>{event.action.trim() ? <span className="text-muted-foreground">, {event.action.trim()},</span> : null} says{event.voiceover ? ' off screen' : ''}: {event.words}</span>}
          </li>)}
        </ol></dd>
      </> : null}
      {row.wardrobe?.length ? <>
        <dt className="pt-px text-[11px] text-muted-foreground" title="What comes off or goes on in this row (or between scenes, on a new scene)">Clothes</dt>
        <dd><ul className="space-y-0.5">{row.wardrobe.map((change, at) => <li key={at}>
          <span className="font-semibold">{nameOf(change.who)}</span>
          {change.off.length ? <span>: off {change.off.join(', ')}</span> : null}
          {change.on.length ? <span>{change.off.length ? '; on ' : ': on '}{change.on.join(', ')}</span> : null}
          {change.where?.trim() ? <span className="text-muted-foreground"> ({change.where})</span> : null}
        </li>)}</ul></dd>
      </> : null}
      {field('Ends', 'Where it leaves everyone at its last frame: the next row starts here', row.ends)}
      {field('Seen', 'Everyone in frame', row.inFrame.join(', '))}
      {field('Sound', 'The room\'s sound and the non-verbal sounds', row.soundscape, 'text-muted-foreground')}
      {field('Music', 'Music over the row', row.music, 'text-muted-foreground')}
    </dl>
  </li>
}

/** The script's head: what was asked, the logline, the look, the voices and the problems its checks kept. */
function ScriptHead({ script, nameOf }: { script: ScratchScript; nameOf: (id: string) => string }) {
  return <div className="space-y-2">
    <p className="font-serif text-ui leading-snug">{script.logline}</p>
    {script.request.trim() ? <p className="line-clamp-2 text-small text-muted-foreground" title={script.request}>Asked: {script.request}</p> : null}
    {script.style.trim() ? <p className="text-small"><span className="text-muted-foreground">Look:</span> {script.style}</p> : null}
    {script.cast.length ? <ul className="space-y-0.5 text-small">
      {script.cast.map((voice) => <li key={voice.id}>
        <span className="font-semibold text-sky-700 dark:text-sky-300">{nameOf(voice.id)}</span> <span className="text-muted-foreground">({voice.id}{typeof voice.age === 'number' ? `, ${voice.age}` : ', no age stated'})</span>
        {voice.look.trim() ? ` · ${voice.look}` : ''}{voice.voice.trim() ? <span className="text-muted-foreground"> · {voice.voice}</span> : null}
        <span className="block pl-3 text-muted-foreground" title="What they wear when the story starts: clothes change only through a row that shows it">Wears: {voice.wears ? voice.wears.join(', ') || 'nothing' : 'not on record'}</span>
      </li>)}
    </ul> : null}
    {script.problems.length ? <div className="rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-small">
      <p className="font-medium text-amber-800 dark:text-amber-300">Kept with {plural(script.problems.length, 'problem')} its checks still found:</p>
      <ul className="mt-1 list-disc space-y-0.5 pl-4">{script.problems.map((problem, at) => <li key={at}>{problem}</li>)}</ul>
    </div> : null}
  </div>
}

export function ScriptDialog({ sessionId, open, onOpenChange }: { sessionId: string; open: boolean; onOpenChange: (open: boolean) => void }) {
  const script = useScratchPart(sessionId, selectScript) ?? null
  const written = useScratchPart(sessionId, selectWritten) ?? []
  const cast = useScratchPart(sessionId, selectCast) ?? []
  const queryClient = useQueryClient()
  const [ask, setAsk] = useState('')
  const [sent, setSent] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)
  const progress = script ? scriptProgress(script) : null
  // a new script (or another version) starts its own lay out and confirmation
  useEffect(() => { setConfirming(false); setDone(null) }, [script?.version])
  useEffect(() => { if (!open) { setSent(false); setError(null); setDone(null); setConfirming(false) } }, [open])

  const nameOf = (id: string) => script?.cast.find((voice) => voice.id === id || voice.name === id)?.name || cast.find((voice) => voice.id === id)?.name || id
  // each written row's length: its own when the writer gave one, else what its events take
  const lengths = useMemo(() => {
    if (!script) return []
    const wardrobe = wardrobeRows(script)
    return script.rows.map((row, index) => row.written && !row.keep ? (({ seconds, stated }) => ({ value: seconds, stated }))(rowLength(script, index, wardrobe)) : null)
  }, [script])
  // laying out rewrites the words of the rows the script writes; rows that already match are left alone
  const rewrites = script ? script.rows.flatMap((row, index) => !row.keep && row.written && written[index] ? [index + 1] : []) : []

  const send = async () => {
    if (!ask.trim()) return
    setBusy(true)
    setError(null)
    try {
      await askForScript(queryClient, sessionId, ask, Boolean(script))
      setAsk('')
      setSent(true)
    } catch (cause) { setError(errorMessage(cause)) } finally { setBusy(false) }
  }
  const carryOn = async () => {
    if (!progress?.left.length) return
    setBusy(true)
    setError(null)
    try {
      await continueScript(queryClient, sessionId, progress.left)
      setSent(true)
    } catch (cause) { setError(errorMessage(cause)) } finally { setBusy(false) }
  }
  const layOut = async () => {
    if (!script) return
    if (rewrites.length && !confirming) { setConfirming(true); return }
    setBusy(true)
    setError(null)
    setConfirming(false)
    // the user's own change shows at once on the page, never staged for Bit
    markUserEdit()
    try {
      const { layout } = await applyScratchScript({ data: { sessionId } })
      setDone(layoutLine(layout))
      await queryClient.invalidateQueries({ queryKey: scratchViewQuery(sessionId).queryKey })
    } catch (cause) { setError(errorMessage(cause)) } finally {
      markUserEdit()
      setBusy(false)
    }
  }

  const status = script
    ? <>
      <Badge tone="muted" title={`Written ${new Date(script.at).toLocaleString()}`}>v{script.version}</Badge>
      {progress ? <Badge tone={progress.left.length ? 'warn' : 'muted'} title={progress.left.length ? `Rows ${rowsWords(progress.left)} are planned and not written yet` : 'Every planned row is written'}>{plural(progress.planned, 'row')} planned · {progress.written} written</Badge> : null}
      <Badge tone={script.appliedAt === null ? 'warn' : 'good'} title={script.appliedAt === null ? 'The rows do not have this script\'s words yet' : `Laid out on the rows ${new Date(script.appliedAt).toLocaleString()}`}>{script.appliedAt === null ? 'Not laid out' : 'Laid out'}</Badge>
    </>
    : null
  return <Modal open={open} onOpenChange={onOpenChange} width="xl" icon={ScrollText} title="Script" titleExtra={status}
    description="The story of the whole string, written by Bit's script writer: each row's one new beat and what causes it, where it opens and ends, what happens and what is said. Lay it out to write it into the rows; nothing renders until you ask."
    bodyClassName="space-y-4 overflow-y-auto px-5 py-4"
    footer={<>
      {confirming ? <span className="mr-auto self-center text-small text-amber-700 dark:text-amber-300">This rewrites the words of {rowList(rewrites)}. Their takes stay. Click again to go ahead.</span> : null}
      <Button variant="outline" size="sm" onClick={() => onOpenChange(false)}>Close</Button>
      {progress?.left.length ? <Button variant="outline" size="sm" disabled={busy} onClick={() => void carryOn()}
        title={`Ask Bit to have rows ${rowsWords(progress.left)} written and the script laid out on the rows`}>Continue</Button> : null}
      <Button size="sm" disabled={!script || busy} onClick={() => void layOut()}
        title={script ? 'Write the script into the rows: the voices, every row\'s words, beat and ends (rows whose words already match are left alone)' : 'There is no script yet'}>
        {confirming ? 'Rewrite and lay out' : 'Lay out on the rows'}
      </Button>
    </>}>
    <div className="space-y-1.5">
      <label htmlFor="scratch-script-ask" className="text-small font-medium">{script ? 'Ask for a change to the story' : 'Ask Bit for a script'}</label>
      <div className="flex items-end gap-2">
        <Textarea id="scratch-script-ask" rows={2} value={ask} onChange={(event) => setAsk(event.target.value)} spellCheck
          onKeyDown={(event) => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) { event.preventDefault(); void send() } }}
          placeholder={script ? 'e.g. "make him ruder in row 2", "add a row where she locks up after he leaves"' : 'The story you want, in your words: who, where, what happens, any lines to say exactly'}
          className="min-h-14 flex-1 resize-y text-small" />
        <Button size="sm" disabled={!ask.trim() || busy} onClick={() => void send()} title="Send it to Bit (Ctrl+Enter): his script writer writes or revises the script"><Send className="size-3.5" />Ask Bit</Button>
      </div>
      {sent ? <p className="text-small text-muted-foreground">Sent to Bit. His script writer is on it; the script shows here when it is done.</p> : null}
    </div>
    <ErrorLine variant="banner" message={error} onClear={() => setError(null)} />
    {done ? <p className="rounded-md bg-emerald-500/10 px-3 py-2 text-small text-emerald-800 dark:text-emerald-300">{done}</p> : null}
    {script
      ? <>
        <ScriptHead script={script} nameOf={nameOf} />
        <ol className="space-y-2">{script.rows.map((row, index) => <ScriptRowCard key={index} row={row} number={index + 1} nameOf={nameOf} seconds={lengths[index] ?? null} />)}</ol>
      </>
      : <p className="rounded-md border border-dashed border-border px-4 py-6 text-center text-small text-muted-foreground">No script yet. Ask Bit above, or type /script and the story in his panel: his script writer writes the whole string's story, one new beat per row.</p>}
  </Modal>
}

/** The dock's /script dialog: the open session's script. */
function ScriptCommandDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const sessionId = useCurrentScratchId()
  return sessionId ? <ScriptDialog sessionId={sessionId} open={open} onOpenChange={onOpenChange} /> : null
}

/** `/script` shows the string's script; `/script <the story>` asks Bit for it (or for a change to the one there is) through `ask`. */
export function scratchScriptCommand(ask: (text: string) => Promise<void>): AgentPanelCommand {
  return {
    name: 'script',
    description: 'The string\'s script: "/script" shows it, "/script <the story>" has Bit\'s script writer write it',
    Dialog: ScriptCommandDialog,
    run: (args) => args.trim() ? ask(args) : 'dialog',
  }
}
