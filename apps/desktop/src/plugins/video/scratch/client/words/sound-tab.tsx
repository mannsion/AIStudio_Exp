import { memo, type ReactNode } from 'react'
import { R } from '../rows/targets'
import { RawNote } from './controls'
import { useWords, useWordsApi } from './words-context'
import { WordsText } from './words-text'

/** A titled field of a row's Details: its name, what MiniMax does with it, the field. */
function Part({ title, hint, children }: { title: string; hint: string; children: ReactNode }) {
  return <section className="space-y-0.5">
    <h3 className="px-1 text-small font-semibold">{title}</h3>
    <p className="px-1 text-[11px] text-muted-foreground">{hint}</p>
    {children}
  </section>
}

/**
 * Sound: the soundscape (the room's continuous sound and the non-verbal sounds) and the music over the clip; either empty reads
 * as N/A. H3 makes all of it from these words, the sounds the shots tie to their actions and the lines.
 */
export const SoundTab = memo(function SoundTab({ rowId }: { rowId: string }) {
  const words = useWords()
  const { update } = useWordsApi()
  const raw = words.raw !== null
  return <div className="space-y-4 p-3">
    <RawNote />
    <Part title="Soundscape" hint="The room's continuous sound and the non-verbal sounds (breathing, a laugh), one to three sentences with at least one close, clear sound. Never the dialogue; empty is total silence, and speech over silence mumbles. A sound an action makes goes beside that action in the shot.">
      <WordsText large scratch={R.field(rowId, 'soundscape')} label="Soundscape" value={words.soundscape} onChange={(soundscape) => update({ soundscape })} disabled={raw} lines={6}
        placeholder="Rain drumming on the awning, the close squeak of the shop door and the hum of the fridge behind the counter" />
    </Part>
    <Part title="Music" hint="The score over the clip, only when it should have one: instruments, tempo, rhythm and how it builds or fades, no mood words. Empty is no score. Music someone in the scene hears (a radio, a band) goes in the shot.">
      <WordsText large scratch={R.field(rowId, 'music')} label="Music" value={words.music} onChange={(music) => update({ music })} disabled={raw} lines={4}
        placeholder="A slow piano figure under sustained low strings, swelling as the door opens" />
    </Part>
  </div>
})
