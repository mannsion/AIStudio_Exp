import {
  Activity, AudioLines, BookmarkPlus, Combine, Copy, FolderPlus, Mic, Pause, Play,
  Sliders, Sparkles, Users, Volume2, Wand2,
} from 'lucide-react'
import { useMemo } from 'react'
import { AgentPanel, type AgentPanelCommand, type AgentPanelConfig } from '~/components/agent-chat/agent-panel'
import type { ToolResultView, ToolSummary } from '~/components/agent-chat/turn-log'
import { standardAgentCommands } from '~/components/agent-config'
import { Badge } from '~/components/ui/badge'
import { Button } from '~/components/ui/button'
import { PluginLink, usePluginHost, usePluginHostSelector } from '~/lib/plugins/host/context'
import { withTabSession } from '~/lib/session/tab-session'
import { SOUND_MAKE, SOUND_VOICES, soundPlace } from '../../contracts/paths'
import { SOUND_LIBRARY_PROFILE, SOUND_MAKE_PROFILE } from '../../contracts/targets'
import { audioPlayer, formatAudioTime, useAudioPlayer } from '../audio-player'
import { SoundRulesDialog, SoundScopeSetupDialog } from '../library/dialogs'
import { Waveform } from '../waveform'

const str = (value: unknown) => typeof value === 'string' ? value : typeof value === 'number' ? String(value) : ''

type PlayableClipPayload = {
  id: string
  sessionId?: string
  label: string
  operation?: string
  speakerLabel?: string
  seconds?: number
  lufs?: number
  peakDbfs?: number
  seed?: number | null
  peaks?: number[]
  audioUrl?: string
  sampleUrl?: string
  name?: string
}

/** Inline mini waveform player rendered right inside Bit's chat messages whenever Bit creates or inspects clips/voices! */
function InlinePlayableAudio({ item }: { item: PlayableClipPayload }) {
  const player = useAudioPlayer()
  const rawUrl = item.audioUrl || item.sampleUrl || ''
  if (!rawUrl) return null
  const url = rawUrl.startsWith('/') ? withTabSession(rawUrl) : rawUrl
  const trackId = item.sampleUrl ? `voice:${item.id}` : `clip:${item.id}`
  const active = player.track?.id === trackId
  const playing = active && player.playing
  const label = item.label || item.name || 'Audio clip'
  const peaks = Array.isArray(item.peaks) ? item.peaks : []
  const duration = typeof item.seconds === 'number' ? item.seconds : 0
  const track = {
    id: trackId,
    url,
    label,
    subtitle: item.speakerLabel || item.operation || 'Bit audio',
    peaks,
    durationHint: duration,
    downloadUrl: `${url}${url.includes('?') ? '&' : '?'}download=1`,
  }

  return (
    <div className="flex items-center gap-2 rounded-lg border border-border bg-background/80 px-2.5 py-2">
      <Button
        size="icon-sm"
        variant={playing ? 'default' : 'secondary'}
        aria-label={playing ? `Pause ${label}` : `Play ${label}`}
        onClick={() => audioPlayer.toggle(track)}
      >
        {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
      </Button>
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate text-small font-medium">{label}</span>
          <span className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">
            {duration > 0 ? `${formatAudioTime(duration)}` : ''}
            {typeof item.lufs === 'number' ? ` · ${item.lufs.toFixed(1)} LUFS` : ''}
          </span>
        </div>
        <Waveform
          peaks={peaks}
          duration={duration}
          active={active}
          progress={active && player.duration > 0 ? player.currentTime / player.duration : 0}
          height={24}
          onSeek={(f) => audioPlayer.seekFraction(f, track)}
        />
      </div>
    </div>
  )
}

const ClipsResultView: ToolResultView = ({ output }) => {
  const clips = Array.isArray(output.clips)
    ? output.clips as PlayableClipPayload[]
    : output.clip && typeof output.clip === 'object'
      ? [output.clip as PlayableClipPayload]
      : []
  const savedVoice = output.savedVoice && typeof output.savedVoice === 'object'
    ? output.savedVoice as PlayableClipPayload
    : output.voice && typeof output.voice === 'object'
      ? output.voice as PlayableClipPayload
      : null
  const advisories = Array.isArray(output.advisories) ? output.advisories.map(str).filter(Boolean) : []

  if (!clips.length && !savedVoice) return null
  return (
    <div className="flex flex-col gap-1.5">
      {clips.map((clip) => <InlinePlayableAudio key={clip.id} item={clip} />)}
      {savedVoice && (
        <div className="space-y-1">
          <Badge tone="good" icon={BookmarkPlus}>Saved to Voice Bank: {savedVoice.name || savedVoice.label}</Badge>
          {!clips.length && <InlinePlayableAudio item={savedVoice} />}
        </div>
      )}
      {advisories.length > 0 && (
        <p className="text-[11px] text-amber-600 dark:text-amber-400">{advisories.join(' ')}</p>
      )}
    </div>
  )
}

const CreatedLinkView: ToolResultView = ({ output }) => {
  const href = str(output.href)
  const name = str(output.name)
  if (!href) return null
  return <PluginLink href={href} className="text-small font-medium text-primary underline-offset-2 hover:underline">Open {name || href}</PluginLink>
}

const MAKE_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  generate_custom_voice: ({ input, running }) => `${running ? 'Generating' : 'Generated'} CustomVoice (${str(input.speaker) || 'speaker'})`,
  design_voice: ({ running }) => running ? 'Designing voice with Qwen3-TTS 1.7B…' : 'Designed new voice',
  clone_voice: ({ running }) => running ? 'Cloning voice…' : 'Synthesized cloned voice',
  design_and_clone: ({ running }) => running ? 'Designing & cloning consistent voice…' : 'Designed & cloned voice lines',
  generate_dialogue: ({ input, running }) => {
    const count = Array.isArray(input.lines) ? input.lines.length : 0
    return `${running ? 'Synthesizing' : 'Synthesized'} ${count || ''} dialogue lines`.trim()
  },
  stitch_clips: ({ running }) => running ? 'Stitching clips…' : 'Stitched audio sequence',
  process_clip: ({ running }) => running ? 'Post-processing audio…' : 'Created processed clip',
  inspect_clip: () => 'Inspected clip acoustics & recipe',
  find_clips: () => 'Searched session clips',
  select_clip: ({ input }) => `Updated clip${input.kept === true ? ' (kept)' : ''}`,
  delete_clips: () => 'Deleted clips',
  voices: () => 'Checked Workspace Voice Bank',
  save_voice: ({ input }) => `Saved "${str(input.name) || 'voice'}" to Voice Bank`,
  update_voice: () => 'Updated Voice Bank entry',
  delete_voice: () => 'Deleted voice from Voice Bank',
  engines: () => 'Checked installed sound engines & Weightroom models',
  set_setup: () => 'Updated session sound setup',
  set_rules: () => 'Updated session sound rules',
  tokenize_check: ({ running }) => running ? 'Running 12Hz speech tokenizer check…' : 'Completed 12Hz codec inspection',
}

const LIBRARY_TOOL_SUMMARIES: Record<string, ToolSummary> = {
  create_session: ({ input }) => `Created Sound session "${str(input.name)}"`,
  delete_session: () => 'Deleted Sound session',
  move_session: () => 'Moved Sound session',
  create_folder: ({ input }) => `Created Sound folder "${str(input.name)}"`,
  update_folder: () => 'Updated Sound folder',
  delete_folder: () => 'Deleted Sound folder',
  set_setup: ({ input }) => `Updated ${str(input.scope)} sound setup`,
  set_rules: ({ input }) => `Updated ${str(input.scope)} sound rules`,
  engines: () => 'Checked sound engines & Weightroom models',
  voices: () => 'Checked Workspace Voice Bank',
  design_voice: ({ input, running }) => `${running ? 'Designing' : 'Designed'} voice "${str(input.name)}" into Voice Bank`,
  update_voice: () => 'Updated voice',
  delete_voice: () => 'Deleted voice',
}

const MAKE_TOOL_VIEWS: Record<string, ToolResultView> = {
  generate_custom_voice: ClipsResultView,
  design_voice: ClipsResultView,
  clone_voice: ClipsResultView,
  design_and_clone: ClipsResultView,
  generate_dialogue: ClipsResultView,
  stitch_clips: ClipsResultView,
  process_clip: ClipsResultView,
  inspect_clip: ClipsResultView,
  save_voice: ClipsResultView,
  tokenize_check: ClipsResultView,
}

const LIBRARY_TOOL_VIEWS: Record<string, ToolResultView> = {
  create_session: CreatedLinkView,
  create_folder: CreatedLinkView,
  design_voice: ClipsResultView,
}

const SOUND_ACTIVITY_ICONS = {
  'sound-generate': Mic,
  'sound-design': Sparkles,
  'sound-clone': Copy,
  'sound-design-clone': Wand2,
  'sound-dialogue': Users,
  'sound-stitch': Combine,
  'sound-process': Sliders,
  'sound-tokenize': Activity,
  'sound-design-voice': BookmarkPlus,
}

/** Right dock for the Sound plugin: Bit (`sound-make` inside a Make session, `sound-library` everywhere else). */
export function SoundDock() {
  const host = usePluginHost()
  const pathname = usePluginHostSelector((s) => s.location.pathname)
  const workspaceId = usePluginHostSelector((s) => s.workspace?.storeId ?? null)
  const place = soundPlace(pathname)
  const sessionId = place.part === 'make' ? place.sessionId ?? null : null

  const makeConfig = useMemo<AgentPanelConfig | null>(() => {
    if (!sessionId) return null
    const sessionCommands: AgentPanelCommand[] = [
      {
        name: 'config',
        description: 'Configure Qwen3-TTS variant, Weightroom checkpoint override, loudness and sampling',
        aliases: ['setup'],
        Dialog: ({ open, onOpenChange }) => (
          <SoundScopeSetupDialog open={open} onOpenChange={onOpenChange} target={{ kind: 'session', sessionId }} />
        ),
      },
      {
        name: 'rules',
        description: 'Edit vocal direction, pronunciation, casting and loudness rules for this session',
        Dialog: ({ open, onOpenChange }) => (
          <SoundRulesDialog open={open} onOpenChange={onOpenChange} target={{ kind: 'session', sessionId }} />
        ),
      },
      {
        name: 'voices',
        description: 'Open the Workspace Voice Bank',
        run: () => void host.navigation.open(SOUND_VOICES),
      },
      ...standardAgentCommands({ profileId: SOUND_MAKE_PROFILE, subjectId: sessionId }),
    ]
    return {
      profileId: SOUND_MAKE_PROFILE,
      activityIcons: SOUND_ACTIVITY_ICONS,
      toolSummaries: MAKE_TOOL_SUMMARIES,
      toolViews: MAKE_TOOL_VIEWS,
      commands: sessionCommands,
      intro: {
        icon: AudioLines,
        title: 'Direct voices, dialogues & sound with Bit',
        text: 'Bit knows every Qwen3-TTS mode: natural-language Voice Design, 9 studio CustomVoice speakers with emotion direction, 3-second zero-shot cloning, Design → Clone character locking, multi-speaker dialogues, and FFmpeg mastering.',
        suggestions: [
          'Design a warm smoky noir detective voice, audition 2 takes, and save the best one to my Voice Bank',
          'Write and voice a tense 4-line dialogue between Ryan (urgent) and Serena (calm) with natural pauses',
          'Clone my Voice Bank voice for a 15-second trailer intro normalized to -16 LUFS and export MP3',
          'Check the acoustics on my latest clip and tighten the silences',
        ],
      },
      placeholder: 'Ask Bit to design a voice, direct a scene, clone a sample, or master a clip…',
      hint: 'Enter sends · Shift+Enter new line · /config · /rules · /voices',
    }
  }, [sessionId, host])

  const libraryConfig = useMemo<AgentPanelConfig | null>(() => {
    if (!workspaceId) return null
    const commands: AgentPanelCommand[] = [
      {
        name: 'make',
        description: 'Open Sound › Make library',
        run: () => void host.navigation.open(SOUND_MAKE),
      },
      {
        name: 'voices',
        description: 'Open the Workspace Voice Bank',
        run: () => void host.navigation.open(SOUND_VOICES),
      },
      ...standardAgentCommands({ profileId: SOUND_LIBRARY_PROFILE, subjectId: workspaceId }),
    ]
    return {
      profileId: SOUND_LIBRARY_PROFILE,
      activityIcons: { ...SOUND_ACTIVITY_ICONS, 'create-folder': FolderPlus },
      toolSummaries: LIBRARY_TOOL_SUMMARIES,
      toolViews: LIBRARY_TOOL_VIEWS,
      commands,
      intro: {
        icon: Volume2,
        title: 'Cast voices & organize Sound › Make with Bit',
        text: 'Bit can organize folders with inherited Qwen3-TTS setup & rules, spin up new Sound › Make sessions, or design reusable cast voices directly into your Workspace Voice Bank.',
        suggestions: [
          'Design 3 distinct RPG cast voices (narrator, tavern keeper, rogue) and save them to the Voice Bank',
          'Create a "Trailer VO" folder with -14 LUFS loudness and a new Make session inside it',
          'Which Qwen3-TTS checkpoints are installed in Weightroom right now?',
        ],
      },
      placeholder: 'Ask Bit to cast voices, create Sound folders/sessions, or check Weightroom TTS models…',
      hint: 'Enter sends · Shift+Enter new line · /voices · /make',
    }
  }, [workspaceId, host])

  if (sessionId && makeConfig) {
    return <AgentPanel key={`sound-session:${sessionId}`} config={makeConfig} subjectId={sessionId} />
  }
  if (workspaceId && libraryConfig) {
    return <AgentPanel key={`sound-library:${workspaceId}`} config={libraryConfig} subjectId={workspaceId} />
  }
  return null
}
