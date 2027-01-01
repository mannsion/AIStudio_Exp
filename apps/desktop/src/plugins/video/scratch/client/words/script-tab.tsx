import { Camera } from 'lucide-react'
import { memo, useRef, useState } from 'react'
import { useDraftText } from '~/lib/hooks/use-draft'
import { usePointerDrag } from '~/lib/hooks/use-pointer-drag'
import { cn } from '~/lib/utils'
import { cameraPhrase, H3_CAMERA, H3_WORDS_PER_SECOND, h3SpeechBudget, h3SpokenWords, type H3CameraMove } from '~/lib/video/h3'
import { shotSentences, timeMark } from '~/lib/video/h3-prompt'
import type { H3Line } from '~/lib/video/types'
import { R } from '../rows/targets'
import { useScratchActions, useScratchSelect } from '../state/scratch-context'
import { AddButton, INPUT, Line, parseTime, RawNote, RemoveButton, SELECT, TimeInput } from './controls'
import { insertShot, moveShot, newLine, removeShot } from './shots'
import { useWords, useWordsApi } from './words-context'
import { WordsText } from './words-text'

/** H3 takes at most this many shots and lines in one clip (the words' bounds, contracts/validation.ts). */
const SHOTS_MAX = 12
const LINES_MAX = 60
const percent = (at: number, seconds: number) => `${Math.max(0, Math.min(100, (at / seconds) * 100))}%`

/**
 * The clip's ruler: 0 to the row's length, a tick every second and a time every 5 s, each shot a segment; a cut's edge drags to
 * move it (between its neighbours, a quarter second apart).
 */
function Ruler({ seconds, disabled }: { seconds: number; disabled: boolean }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const box = useRef<HTMLDivElement>(null)
  const shots = useRef(words.shots)
  shots.current = words.shots
  // a cut's handle drags it: the press names the cut and where the ruler is
  const press = useRef<{ index: number; rect: DOMRect } | null>(null)
  const drag = usePointerDrag({
    onStart: (event) => {
      if (disabled || !box.current) return false
      event.preventDefault()
      press.current = { index: Number(event.currentTarget.dataset.cut), rect: box.current.getBoundingClientRect() }
    },
    onMove: ({ x }) => {
      const held = press.current
      if (held) update({ shots: moveShot(shots.current, held.index, ((x - held.rect.left) / held.rect.width) * seconds, seconds) })
    },
    onEnd: () => {
      press.current = null
      flush()
    },
  })
  const whole = Math.floor(seconds)
  // the times every 5 s, but none so close to the end that it runs into the clip's own
  const marks = Array.from({ length: Math.floor(seconds / 5) + 1 }, (_, at) => at * 5).filter((at) => at === 0 || seconds - at > 1.6)
  return <div ref={box} aria-hidden className="relative mx-1 mt-0.5 h-7 select-none">
    {Array.from({ length: whole + 1 }, (_, at) => <span key={at} className={cn('absolute top-0 w-px', at % 5 === 0 ? 'h-2.5 bg-muted-foreground/50' : 'h-1.5 bg-border')} style={{ left: percent(at, seconds) }} />)}
    {marks.map((at) => <span key={at} className="absolute top-0 pl-1 text-[9px] leading-3 text-muted-foreground tabular-nums" style={{ left: percent(at, seconds) }}>{timeMark(at)}</span>)}
    <span className="absolute top-0 right-0 text-[9px] leading-3 text-muted-foreground tabular-nums">{timeMark(seconds)}</span>
    <div className="absolute inset-x-0 bottom-0 h-3.5 overflow-hidden rounded-sm bg-muted/60">
      {words.shots.map((shot, index) => {
        const from = index === 0 ? 0 : shot.at
        const to = Math.min(seconds, words.shots[index + 1]?.at ?? seconds)
        if (from >= seconds) return null
        return <span key={shot.id} title={`Shot ${index + 1}: ${timeMark(from)}–${timeMark(to)}`}
          className={cn('absolute inset-y-0 truncate border-l border-orange-500/80 px-1 text-[9px] leading-3.5 text-orange-900 dark:text-orange-200', index % 2 ? 'bg-orange-500/15' : 'bg-orange-500/30')}
          style={{ left: percent(from, seconds), width: percent(Math.max(0, to - from), seconds) }}>{index + 1}{shot.text ? ` ${shot.text}` : ''}</span>
      })}
    </div>
    {words.shots.map((shot, index) => index > 0 && shot.at < seconds
      ? <span key={shot.id} data-cut={index} onPointerDown={drag.onPointerDown} title={`Drag to move cut ${index} (${timeMark(shot.at)})`}
        className={cn('absolute bottom-0 z-10 h-4 w-2 -translate-x-1/2', disabled ? 'pointer-events-none' : 'cursor-col-resize')} style={{ left: percent(shot.at, seconds) }}>
        <span className="mx-auto block h-full w-0.5 bg-orange-500" />
      </span>
      : null)}
  </div>
}

/** The camera helper of a shot: a move, how far, how fast, written into the shot's words at the cursor as one sentence. */
function CameraHelper({ onInsert, disabled }: { onInsert: (phrase: string) => void; disabled: boolean }) {
  const [move, setMove] = useState<H3CameraMove>('Push In')
  const [amplitude, setAmplitude] = useState<'small' | 'large' | ''>('small')
  const [speed, setSpeed] = useState<'slow' | 'fast' | ''>('slow')
  const phrase = cameraPhrase(move, amplitude || null, speed || null)
  return <span className="flex shrink-0 items-center">
    <select aria-label="Camera move" value={move} disabled={disabled} onChange={(event) => setMove(event.target.value as H3CameraMove)} className={cn(SELECT, 'w-[86px]')}>
      {H3_CAMERA.moves.map((item) => <option key={item}>{item}</option>)}
    </select>
    <select aria-label="How far the camera moves" title="How far" value={amplitude} disabled={disabled} onChange={(event) => setAmplitude(event.target.value as typeof amplitude)} className={cn(SELECT, 'w-[46px]')}>
      <option value="">any</option>{H3_CAMERA.amplitudes.map((item) => <option key={item} value={item}>{item}</option>)}
    </select>
    <select aria-label="How fast the camera moves" title="How fast" value={speed} disabled={disabled} onChange={(event) => setSpeed(event.target.value as typeof speed)} className={cn(SELECT, 'w-[42px]')}>
      <option value="">any</option>{H3_CAMERA.speeds.map((item) => <option key={item} value={item}>{item}</option>)}
    </select>
    <button type="button" aria-label="Write the camera move into the shot" title={`Write “${phrase}” into the shot at the cursor`} disabled={disabled} onClick={() => onInsert(phrase)}
      className="grid size-5 place-items-center rounded-sm text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-40"><Camera className="size-3" /></button>
  </span>
}

/** The shot a line is said in, as the prompt places it: a line past the last shot is said in the last one. */
const shotOfLine = (line: H3Line, shots: number) => Math.min(Math.max(line.shot, 1), Math.max(1, shots))

/**
 * One spoken line, under its shot: who says it (a voice of the string's cast), what they do as they say it, the exact words, the
 * language, where in its shot it is said (H3 reads the shot's sentences and its lines in that order), whether it is a voiceover
 * (the lips stay closed), ×.
 */
function LineRow({ rowId, index }: { rowId: string; index: number }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const cast = useScratchSelect((data) => data.session.cast)
  const line = words.lines[index]!
  const raw = words.raw !== null
  const setLine = (patch: Partial<H3Line>) => update({ lines: words.lines.map((item, at) => at === index ? { ...item, ...patch } : item) })
  const known = cast.some((speaker) => speaker.id === line.speaker)
  // the sentences of its shot it may follow: after the last one is the same as at the end
  const sentences = shotSentences(words.shots[shotOfLine(line, words.shots.length) - 1]?.text ?? '').length
  const place = line.after === undefined || line.after >= sentences ? '' : String(line.after)
  return <Line scratch={R.line(rowId, index)} className="ml-[86px] items-center rounded-sm bg-sky-500/[0.04]">
    <select aria-label={`Who says line ${index + 1}`} title={known ? 'Who says it (a voice of the string, in Voices)' : `${line.speaker} is not in the string's voices: pick one, or cast it in Voices`}
      value={line.speaker} disabled={raw} onChange={(event) => { setLine({ speaker: event.target.value }); flush() }}
      className={cn(SELECT, 'h-6 w-28 text-small font-semibold text-sky-700 dark:text-sky-300', !known && 'text-destructive dark:text-destructive')}>
      {cast.map((speaker) => <option key={speaker.id} value={speaker.id}>{speaker.name?.trim() ? `${speaker.name.trim()} (${speaker.id})` : speaker.id}</option>)}
      {known ? null : <option value={line.speaker}>{line.speaker}</option>}
    </select>
    <WordsText large label={`What ${line.speaker} does as they say line ${index + 1}`} value={line.action ?? ''} onChange={(action) => setLine({ action })} disabled={raw} className="w-[30%]"
      title="What the speaker does as they say it, written before &quot;says&quot;" placeholder="looks up from the till" />
    <span className="shrink-0 text-small text-muted-foreground">says</span>
    <WordsText large label={`Words of line ${index + 1}`} value={line.words} onChange={(text) => setLine({ words: text })} disabled={raw} className="flex-1" lines={3}
      title="The words, exactly as they are said (no quotes)" placeholder="The words, exactly as they are said" />
    <input aria-label={`Language of line ${index + 1}`} title="The language it is said in" value={line.language} disabled={raw} spellCheck={false}
      onChange={(event) => setLine({ language: event.target.value })} onBlur={flush} className={cn(INPUT, 'h-6 w-20 text-small')} />
    <select aria-label={`Where line ${index + 1} is said in its shot`} title="Where in its shot the line is said: H3 reads the shot's sentences and its lines in this order"
      value={place} disabled={raw} onChange={(event) => { setLine({ after: event.target.value === '' ? undefined : Number(event.target.value) }); flush() }}
      className={cn(SELECT, 'h-6 w-[92px] text-small')}>
      <option value="">at the end</option>
      {sentences > 0 ? <option value="0">at the start</option> : null}
      {Array.from({ length: Math.max(0, sentences - 1) }, (_, at) => <option key={at} value={at + 1}>after sentence {at + 1}</option>)}
    </select>
    <button type="button" aria-pressed={line.voiceover} disabled={raw} onClick={() => { setLine({ voiceover: !line.voiceover }); flush() }}
      title={line.voiceover ? 'Voiceover: said off screen, the lips stay closed. Click: said on screen.' : 'Said on screen. Click: a voiceover (the lips stay closed).'}
      className={cn('h-6 shrink-0 rounded-sm px-1.5 text-[11px] font-semibold outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-50', line.voiceover ? 'bg-violet-500/20 text-violet-700 dark:text-violet-300' : 'text-muted-foreground/70 hover:bg-muted hover:text-foreground')}>VO</button>
    <RemoveButton label={`Remove line ${index + 1}`} disabled={raw} onClick={() => { update({ lines: words.lines.filter((_, at) => at !== index) }); flush() }} />
  </Line>
}

/** "+ Line" under a shot: a line said by the shot's last speaker (else the first voice of the cast). */
function AddLine({ shot }: { shot: number }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const cast = useScratchSelect((data) => data.session.cast)
  const { openDetails, read } = useScratchActions()
  const speaker = words.lines.filter((line) => shotOfLine(line, words.shots.length) === shot).at(-1)?.speaker ?? words.lines.at(-1)?.speaker ?? cast[0]?.id
  const full = words.lines.length >= LINES_MAX
  if (!speaker) {
    return <Line className="ml-[86px] items-center">
      <span className="text-[11px] text-muted-foreground">Lines need a voice:</span>
      <button type="button" onClick={() => { const open = read().state.details; if (open) openDetails(open, 'voices') }} className="rounded-sm px-1 text-[11px] text-primary underline-offset-2 hover:underline">cast one in Voices</button>
    </Line>
  }
  return <Line className="ml-[86px] items-center">
    <AddButton onClick={() => { update({ lines: [...words.lines, newLine(speaker, shot)] }); flush() }} disabled={full || words.raw !== null} title={full ? `A row takes at most ${LINES_MAX} lines` : `A spoken line in shot ${shot}`}>Line</AddButton>
  </Line>
}

/** One shot: when it cuts in (shot 1 from the start), what happens, the camera helper, ×; then the lines said in it. */
function ShotBlock({ rowId, index, seconds }: { rowId: string; index: number; seconds: number }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const field = useRef<HTMLTextAreaElement>(null)
  const shot = words.shots[index]!
  const raw = words.raw !== null
  const setShot = (patch: Partial<typeof shot>) => update({ shots: words.shots.map((item, at) => at === index ? { ...item, ...patch } : item) })
  const insert = (phrase: string) => {
    const element = field.current
    const text = shot.text
    const start = element?.selectionStart ?? text.length
    const end = element?.selectionEnd ?? start
    const before = text.slice(0, start)
    const spaced = before && !/\s$/.test(before) ? ` ${phrase}` : phrase
    setShot({ text: before + spaced + text.slice(end) })
    flush()
    requestAnimationFrame(() => { if (!element?.isConnected) return; element.focus(); const at = start + spaced.length; element.setSelectionRange(at, at) })
  }
  const lines = words.lines.flatMap((line, at) => shotOfLine(line, words.shots.length) === index + 1 ? [at] : [])
  return <div className="border-b border-border/50 pb-1 last:border-b-0">
    <Line scratch={R.shot(rowId, index + 1)}>
      <span className="w-3 shrink-0 text-right text-[11px] leading-6 font-semibold text-muted-foreground tabular-nums">{index + 1}</span>
      {index === 0
        ? <TimeInput label="Shot 1 starts at the beginning" title="Shot 1 starts with the clip" value={0} readOnly onCommit={() => {}} />
        : <TimeInput label={`When shot ${index + 1} cuts in`} title={`Shot ${index + 1} cuts in at this time (MM:SS.mmm)`} value={shot.at} disabled={raw}
          onCommit={(at) => { update({ shots: moveShot(words.shots, index, at, seconds) }); flush() }} />}
      <WordsText large inputRef={field} label={`Shot ${index + 1}: what happens`} value={shot.text} onChange={(text) => setShot({ text })} disabled={raw} className="flex-1" lines={8}
        placeholder={index === 0 ? 'What we see and what happens, in order: who does what, how far and how fast, the sounds it makes, how the camera moves' : 'The camera cuts to…'} />
      <CameraHelper onInsert={insert} disabled={raw} />
      {index > 0
        ? <RemoveButton label={`Remove shot ${index + 1}`} disabled={raw} onClick={() => { update(removeShot(words, index)); flush() }} />
        : <span className="w-5 shrink-0" />}
    </Line>
    {lines.map((at) => <LineRow key={words.lines[at]!.id} rowId={rowId} index={at} />)}
    <AddLine shot={index + 1} />
  </div>
}

/** "+ Cut at 00:02.583": a new shot at a time (the middle of the last shot unless another is typed). */
function AddCut({ seconds }: { seconds: number }) {
  const words = useWords()
  const { update, flush } = useWordsApi()
  const [typed, setTyped] = useState<string | null>(null)
  const last = words.shots.length > 1 ? words.shots.at(-1)!.at : 0
  const suggested = Math.round(((last + seconds) / 2) * 100) / 100
  const at = typed === null ? suggested : parseTime(typed)
  const full = words.shots.length >= SHOTS_MAX
  const fits = at !== null && at > 0 && at < seconds && !words.shots.some((shot) => Math.abs(shot.at - at) < 0.25)
  const add = () => {
    if (!fits || full) return
    update(insertShot(words, at!))
    flush()
    setTyped(null)
  }
  return <Line className="items-center">
    <span className="w-3 shrink-0" />
    <AddButton onClick={add} disabled={full || !fits || words.raw !== null} title={full ? `A clip takes at most ${SHOTS_MAX} shots` : fits ? `Cut to a new shot at ${timeMark(at!)}` : 'Type a time inside the clip, away from the other cuts'}>Cut at</AddButton>
    <input aria-label="When the new shot cuts in" value={typed ?? timeMark(suggested)} spellCheck={false} disabled={full || words.raw !== null}
      onChange={(event) => setTyped(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); add() } else if (event.key === 'Escape') { event.stopPropagation(); setTyped(null) } }}
      className={cn(INPUT, 'w-[72px] font-mono tabular-nums', at === null && 'text-destructive')} />
  </Line>
}

/**
 * The row's place in the story, above its shots: its beat (the one new thing that happens in it) with its cause from the script,
 * where it leaves everyone (the next row starts there), and, once its chosen take is described, where that take really ends.
 * Saved after a pause.
 */
function StoryLines({ rowId }: { rowId: string }) {
  // an H3Test shot is no part of a story: it has no beat or ending to plan
  const test = useScratchSelect((data) => data.session.kind === 'test')
  const beat = useScratchSelect((data) => data.session.rows.find((row) => row.id === rowId)?.beat ?? '')
  const ends = useScratchSelect((data) => data.session.rows.find((row) => row.id === rowId)?.ends ?? '')
  const real = useScratchSelect((data) => {
    const chosen = data.session.rows.find((row) => row.id === rowId)?.chosenTakeId
    const take = chosen ? data.takes.find((item) => item.id === chosen) : undefined
    return take?.ending?.state === 'ready' ? take.ending.caption : null
  })
  // what makes the beat happen, as the script says (script row N is row N)
  const cause = useScratchSelect((data) => {
    const row = data.session.script?.rows[data.rowIndex.get(rowId) ?? -1]
    return row && !row.keep && row.cause.trim() ? row.cause : null
  })
  const { setRow } = useScratchActions()
  const beatDraft = useDraftText(beat, (text) => void setRow(rowId, { beat: text }), { delayMs: 600 })
  const endsDraft = useDraftText(ends, (text) => void setRow(rowId, { ends: text }), { delayMs: 600 })
  const field = (label: string, title: string, draft: typeof beatDraft, placeholder: string) => <label className="flex items-center gap-2" title={title}>
    <span className="w-16 shrink-0 text-[11px] text-muted-foreground">{label}</span>
    <input value={draft.value} onChange={(event) => draft.onChange(event.target.value)} onFocus={draft.onFocus} onBlur={draft.onBlur} placeholder={placeholder} spellCheck={false}
      aria-label={label} className={cn(INPUT, 'h-6 flex-1 text-small')} />
  </label>
  if (test) return null
  return <div className="space-y-1 border-b border-border/60 px-2 pt-1 pb-2">
    {field('Beat', 'The one new thing that happens in this row: the story moves on, and nothing an earlier row showed happens again', beatDraft, 'What new happens in this row')}
    {cause ? <p className="pl-[4.5rem] text-[11px] text-muted-foreground" title="What in the row before makes this beat happen, as the script says">Because {cause}</p> : null}
    {field('Ends on', 'Where this row leaves everyone at its last frame: the next row starts here', endsDraft, 'Where it leaves everyone')}
    {real ? <p className="pl-[4.5rem] text-[11px] text-muted-foreground" title="The chosen take's last frame, described by the picture judge: the next row starts here">Its take really ends on: {real}</p> : null}
  </div>
}

/**
 * Script: the row's shots on its ruler (H3's `[Shot N] At MM:SS.mmm` cuts inside one generation), each with what happens and the
 * lines said in it, and how much the lines say against what the row holds.
 */
export const ScriptTab = memo(function ScriptTab({ rowId, seconds }: { rowId: string; seconds: number }) {
  const words = useWords()
  // a row that continues starts on a replayed second; row 1 and a new scene do not
  const later = useScratchSelect((data) => (data.rowIndex.get(rowId) ?? 0) > 0 && data.session.rows[data.rowIndex.get(rowId)!]?.fresh !== true)
  const raw = words.raw !== null
  const spoken = h3SpokenWords(words)
  const budget = h3SpeechBudget(seconds, later)
  return <div className="py-1">
    <StoryLines rowId={rowId} />
    <RawNote />
    <div className="flex items-baseline gap-1.5 px-2 pt-0.5 text-[11px] text-muted-foreground" title={`People speak about ${H3_WORDS_PER_SECOND} words a second; the first ${later ? 'two seconds (the row above\'s end replays there)' : 'second'} and the last second stay quiet, and a line never crosses into the next row.`}>
      <span>Speech</span>
      <span className={cn('font-semibold tabular-nums', spoken > budget ? 'text-amber-600 dark:text-amber-400' : 'text-foreground')}>{spoken}</span>
      <span>of about {budget} words</span>
    </div>
    <Ruler seconds={seconds} disabled={raw} />
    {words.shots.map((shot, index) => <ShotBlock key={shot.id} rowId={rowId} index={index} seconds={seconds} />)}
    <AddCut seconds={seconds} />
  </div>
})
