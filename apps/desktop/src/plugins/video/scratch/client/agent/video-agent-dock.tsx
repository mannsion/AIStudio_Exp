import { ArrowUpDown, Check, Clapperboard, Eye, Film, Headphones, Image as ImageIcon, Mic, PenLine, Play, Plus, Repeat, Scissors, ScrollText, SlidersHorizontal, Square, Trash2, X, Zap } from 'lucide-react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useMemo, useState } from 'react'
import { cn } from '~/lib/utils'
import { scratchCalls } from '../calls'
import { type H3Run, runProgress } from '../../domain/h3run'
import { activeOutput } from '../../domain/rows'
import { AgentPanel, type AgentPanelCommand, type AgentPanelConfig, type AttachedItem } from '~/components/agent-chat/agent-panel'
import { pictureAttachment } from '~/components/agent-chat/drag-payload'
import { standardAgentCommands } from '~/components/agent-config'
import { PicturePicker, type PicturePlace } from '~/components/pictures/picture-picker'
import { Button } from '~/components/ui/button'
import { pictureUrl } from '~/lib/pictures/api'
import type { DraggedPicture } from '~/lib/pictures/types'
import { ImageLibraryAttachments } from '~/lib/plugins/capabilities/image-library-ui'
import { modelLibraryNavigation } from '~/lib/plugins/capabilities/model-library'
import { usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { videoPlace } from '~/plugins/video/contracts/paths'
import { ScratchBitLine } from '../bit/scratch-bit'
import { scratchConfigCommand } from './config-dialog'
import { scratchViewQuery } from '../api'
import { agentConversationQuery } from '~/lib/agents/api'
import { askForScript, scratchScriptCommand } from '../script/script-dialog'
import { WorkBanner } from '../page/stop-all'
import { mediaPictureRef } from '../../contracts/storage'
import { WRITER } from '../../contracts/targets'
import type { ScratchView } from '../../contracts/types'
import { VIDEO_PROFILE, useCurrentScratchId, useScratchPart, useScratchWrite } from './scratch-session'
import { VIDEO_TOOL_SUMMARIES, VIDEO_TOOL_VIEWS } from './tool-views'

/** Bit's line while a tool runs (what his bubble says on the page), at the top of the panel. */
const BitBanner = ({ subjectId }: { subjectId: string }) => <ScratchBitLine sessionId={subjectId} />
/** A Scratch string's banner: Bit's line, then what works now with numbers and Stop all, while anything does. */
const ScratchBanner = ({ subjectId }: { subjectId: string }) => <><BitBanner subjectId={subjectId} /><WorkBanner sessionId={subjectId} /></>

/** The session's ready PNG pictures in the bin (the ones that are pictures of the app). */
const selectPictures = (view: ScratchView | null) => view?.media.flatMap((item) => item.kind === 'picture' && item.state === 'ready' && item.file?.ext === 'png' ? [{ id: item.id, label: item.label }] : [])

/** The paperclip's picker: this session's bin pictures, the Scratchpad and the imports, all attached as pictures. */
function ScratchPicker({ open, onOpenChange, max, onPick }: { open: boolean; onOpenChange: (open: boolean) => void; max: number; onPick: (items: AttachedItem[]) => void }) {
  const sessionId = useCurrentScratchId()
  const bin = useQuery({ ...scratchViewQuery(sessionId), enabled: open && Boolean(sessionId), select: selectPictures })
  const places = useMemo<PicturePlace[]>(() => [{
    key: 'session', label: 'This session',
    pictures: (bin.data ?? []).map((item) => {
      const ref = mediaPictureRef(sessionId, item.id)
      return { ref, label: item.label, src: pictureUrl(ref, 256) }
    }),
  }], [bin.data, sessionId])
  const attach = useCallback((pictures: DraggedPicture[]) => onPick(pictures.map((picture) => pictureAttachment(picture) as AttachedItem)), [onPick])
  return <PicturePicker open={open} onOpenChange={onOpenChange} max={max} places={places} loading={bin.isPending && open} scratchpad="picture" onPick={attach} />
}

const VIDEO_AGENT: AgentPanelConfig = {
  profileId: VIDEO_PROFILE,
  banner: ScratchBanner,
  activityIcons: {
    read_scratch: Eye, write_prompt: PenLine, write_section: PenLine, set_line: Mic, remove_line: Mic, new_video: Plus, open_video: Eye, add_row: Plus, write_row: PenLine, cut_to: Scissors, uncut: Scissors, set_speaker: Mic, say: Mic, unsay: Mic, set_row: SlidersHorizontal,
    move_row: ArrowUpDown, remove_row: Trash2, make_picture: ImageIcon, use_picture: ImageIcon, render_row: Clapperboard, choose_take: Check,
    stitch: Film, wait: Play, cancel: X, apply_script: ScrollText, write_script: ScrollText, script_report: ScrollText, read_string: Eye, plan_script: ScrollText, write_rows: PenLine,
    // the kinds of activity the tools record
    row: Film, words: PenLine, take: Film, picture: ImageIcon, speaker: Mic, video: SlidersHorizontal,
  },
  toolViews: VIDEO_TOOL_VIEWS,
  toolSummaries: VIDEO_TOOL_SUMMARIES,
  subagents: { [WRITER.id]: WRITER.label },
  intro: {
    icon: Clapperboard,
    title: 'String MiniMax H3 videos together.',
    text: 'I\'m Bit. Each row is one video that continues the one above it, and Stitch joins them into one. I write every row\'s prompt (shots, cuts, voices, sound, music), make the first frame, render takes and choose the ones that string best, all in front of you, so you can change anything I set.',
    suggestions: [
      'Write the script: a coffee shop after closing, a stranger knocks for one bag of grounds, she gives it to him free',
      'Start a string: a cat surfing a wave at sunset, with gulls and surf sounds',
      'Make the first frame a lighthouse in a storm, then add a row where the camera pulls back',
      'Add a row where she turns and speaks one line',
      'Render row 2 with three takes and choose the best',
      'Stitch the string',
    ],
  },
  placeholder: 'e.g. "Row 1: a slow dolly-in on a lighthouse in a storm, with thunder"',
  hint: 'Enter sends · Shift+Enter new line · /script writes the story · /config sets the video and the pictures',
  attachments: {
    Picker: ScratchPicker,
    Chips: ImageLibraryAttachments,
  },
}

/** Beside an H3Test session Bit writes one shot's words: his own greeting, examples and hint there. */
/** H3Test: which video Bit works on, over the chat. */
function ActiveVideoBanner({ subjectId }: { subjectId: string }) {
  const view = useQuery(scratchViewQuery(subjectId)).data
  const rows = view?.session.rows ?? []
  const index = Math.max(0, rows.findIndex((row) => row.id === view?.session.activeRowId))
  // the video Bit's running request is for ("[Video N] …"), when it is not the one open
  const working = useQuery({ ...agentConversationQuery(VIDEO_PROFILE, subjectId), select: runningVideo }).data ?? null
  return <>
    <BitBanner subjectId={subjectId} />
    {view?.run ? <LoopCard sessionId={subjectId} run={view.run} rows={rows.map((row) => ({ id: row.id, done: Boolean(activeOutput(row, view.takes)) }))} /> : null}
    {rows.length ? <div className="flex items-center gap-2 border-b border-border px-3 py-1.5 text-sm">
      <span className="size-2 rounded-full bg-emerald-500" aria-hidden />
      <span className="text-muted-foreground">Active</span>
      <span className="font-semibold tabular-nums">{index + 1}</span>
      {working !== null && working !== index + 1 ? <span className="ml-auto text-muted-foreground">Bit is working on <span className="font-semibold text-foreground tabular-nums">{working}</span></span> : null}
    </div> : null}
  </>
}

/** H3Test's loop in Bit's chat: where it stands, the concept, and Stop (or Go on when it is off). */
function LoopCard({ sessionId, run, rows }: { sessionId: string; run: H3Run; rows: readonly { id: string; done: boolean }[] }) {
  const [sending, setSending] = useState(false)
  const set = (on: boolean) => { setSending(true); void scratchCalls.setAuto(sessionId, on).finally(() => setSending(false)) }
  const step = run.step
  const { done, at, total } = runProgress(run, rows)
  const doing = !step ? (run.waiting ? `waiting: ${run.waiting}` : 'next step soon') : step.kind === 'words' ? `writing video ${at}` : step.kind === 'take' ? `rendering video ${at}` : `making video ${at}`
  const status = run.on ? doing : run.error ? `Stopped: ${run.error}` : run.finishedAt ? 'Finished' : 'Off'
  const fresh = run.mode === 'fresh'
  return <div className={cn('border-b border-border px-3 py-2 text-sm', run.on && 'bg-primary/5')}>
    <div className="flex items-center gap-2">
      <Repeat className={cn('size-3.5 shrink-0', run.on ? 'animate-pulse text-primary' : 'text-muted-foreground')} aria-hidden />
      <span className="font-semibold">{fresh ? 'Loop · originals' : 'Loop · continuing'}</span>
      <span className="tabular-nums text-muted-foreground">{done}{total ? ` / ${total}` : ''} done</span>
      <span className="ml-auto" />
      {run.on
        ? <Button size="sm" variant="destructive" disabled={sending} onClick={() => set(false)}><Square className="size-3" />Stop</Button>
        : <Button size="sm" variant="outline" disabled={sending} onClick={() => set(true)}><Play className="size-3" />Go on</Button>}
    </div>
    {total ? <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-muted"><div className="h-full bg-primary transition-[width]" style={{ width: `${Math.min(100, (done / total) * 100)}%` }} /></div> : null}
    {run.on && run.problem ? <div className="mt-1 truncate text-amber-600 dark:text-amber-400" title={run.problem}>Retrying: {run.problem}</div> : null}
    <div className={cn('mt-1 truncate', run.error && !run.on ? 'text-destructive' : 'text-muted-foreground')} title={run.goal ? `${status} — ${run.goal}` : status}>
      {status}{run.feedback ? <> · steer: <span className="text-foreground">{run.feedback}</span></> : run.goal ? <> · <span className="text-foreground">{run.goal}</span></> : null}
    </div>
  </div>
}

/** The video number a running request names ("[Video 2] fix it"), or null. */
const runningVideo = (conversation: { messages: readonly { role: string; status?: string; content: string }[] } | null): number | null => {
  const running = conversation?.messages.find((message) => message.role === 'user' && message.status === 'pending')
  const named = running ? /^\s*\[Video (\d+)\]/i.exec(running.content)?.[1] : undefined
  return named ? Number(named) : null
}

const H3TEST_AGENT: Pick<AgentPanelConfig, 'intro' | 'placeholder' | 'hint' | 'banner'> = {
  banner: ActiveVideoBanner,
  intro: {
    icon: Zap,
    title: 'One video, one prompt.',
    text: 'I\'m Bit. I write the MiniMax H3 prompt into the box above, the real one H3 reads: what we see and how the camera moves, who says what in which voice, the soundscape, the music. You pick a recipe, press Render, and change anything I wrote.',
    suggestions: [
      'Write the prompt: she turns from the window and whispers one line, rain on the glass',
      'Make the sound richer: close footsteps, a far train, low wind',
      'Give him a deep, slow voice and one short line',
      'Make the camera push in slowly on her face',
      'Shorter: one action, one line',
    ],
  },
  placeholder: 'e.g. "A slow push-in on her face as she laughs, city noise behind"',
  hint: 'Enter sends · Shift+Enter new line · Ctrl+Enter on the page renders',
}

const selectOverrides = (view: ScratchView | null) => view?.session.overrides
const selectRules = (view: ScratchView | null) => view?.session.rules

/**
 * Right dock of Video › Scratch: Bit working the open session; without one it says how to start. It reads only the session's
 * overrides and rules, so a run's progress never redraws the chat.
 */
export function VideoAgentDock() {
  const host = usePluginHost()
  const sessionId = useCurrentScratchId()
  const h3test = usePluginHostSelector((state) => videoPlace(state.location.pathname).part === 'h3test')
  const overrides = useScratchPart(sessionId, selectOverrides)
  const rules = useScratchPart(sessionId, selectRules)
  const write = useScratchWrite(sessionId)
  const queryClient = useQueryClient()
  const config = useMemo<AgentPanelConfig>(() => {
    // H3Test's recipes are on its page: Scratch's /config is not part of it
    const commands: AgentPanelCommand[] = h3test ? [] : [scratchConfigCommand]
    // an H3Test shot has no story to script
    if (sessionId && !h3test) commands.push(scratchScriptCommand((text) => askForScript(queryClient, sessionId, text, Boolean(queryClient.getQueryData(scratchViewQuery(sessionId).queryKey)?.session.script))))
    // the shared commands; the session's overrides and rules save once they have loaded (until then only /agent and /inspect)
    if (sessionId) {
      commands.push(...standardAgentCommands({
        profileId: VIDEO_PROFILE, subjectId: sessionId,
        ...(overrides && rules ? {
          overrides, rules,
          saveOverrides: (next: typeof overrides) => write({ kind: 'overrides', overrides: next }),
          saveRules: (next: typeof rules) => write({ kind: 'rules', rules: next }),
        } : {}),
      }))
    }
    return {
      ...VIDEO_AGENT, ...h3test ? H3TEST_AGENT : {},
      // H3Test: each request says which video it is about, the one active when it was sent (a queued one keeps it)
      ...h3test ? { messagePrefix: (subjectId: string) => {
        const session = queryClient.getQueryData<ScratchView>(scratchViewQuery(subjectId).queryKey)?.session
        if (!session) return ''
        const index = Math.max(0, session.rows.findIndex((row) => row.id === session.activeRowId))
        return `[Video ${index + 1}] `
      } } : {},
      onOpenLink: (route) => { void host.capabilities.get(modelLibraryNavigation)?.openRoute(route) },
      commands,
    }
  }, [sessionId, h3test, overrides, rules, write, host, queryClient])
  return <aside aria-label="Bit" className="flex h-full min-h-0 flex-col border-l border-border bg-card">
    <div className="flex h-10 shrink-0 items-center gap-2 border-b border-border px-3">
      <Headphones className="size-3.5 text-primary" />
      <span className="flex-1 text-small font-medium">Bit · video</span>
      <Button variant="ghost" size="icon-sm" aria-label="Close Bit" onClick={() => host.docks.toggle('right')}><X className="size-3.5" /></Button>
    </div>
    <div className="min-h-0 flex-1">
      {sessionId
        ? <AgentPanel key={sessionId} config={config} subjectId={sessionId} />
        : <div className="p-5 text-ui text-muted-foreground">Open or start a Scratch session to work with Bit. He strings H3 videos together with you: a prompt per row, takes you choose, one stitched video.</div>}
    </div>
  </aside>
}
