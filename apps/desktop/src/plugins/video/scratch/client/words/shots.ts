import type { H3Line, H3Shot, H3Words } from '~/lib/video/types'

/** What a change to the shots leaves in the words: the shots in time order and the lines kept on the shots they were on. */
export type ShotsPatch = Pick<H3Words, 'shots' | 'lines'>

const newId = () => crypto.randomUUID()

/** A cut mark added at a time (shot 1 starts at 0, so a cut is always a later shot). Lines on later shots move down with them. */
export function insertShot(words: Pick<H3Words, 'shots' | 'lines'>, at: number): ShotsPatch {
  const shots = [...words.shots]
  let index = shots.findIndex((shot, i) => i > 0 && shot.at > at)
  if (index === -1) index = shots.length
  shots.splice(index, 0, { id: newId(), at: Math.round(at * 100) / 100, text: '' })
  // shot numbers are positions: the lines of shots from the new one on move one down
  const lines = words.lines.map((line): H3Line => line.shot >= index + 1 ? { ...line, shot: line.shot + 1 } : line)
  return { shots, lines }
}

/** A shot taken out; its lines move to the shot before it and later ones one up. Shot 1 stays. */
export function removeShot(words: Pick<H3Words, 'shots' | 'lines'>, index: number): ShotsPatch {
  if (index <= 0 || index >= words.shots.length) return { shots: words.shots, lines: words.lines }
  const number = index + 1
  return {
    shots: words.shots.filter((_, i) => i !== index),
    lines: words.lines.map((line): H3Line => line.shot === number ? { ...line, shot: number - 1 } : line.shot > number ? { ...line, shot: line.shot - 1 } : line),
  }
}

/** A cut mark moved to a time, kept between its neighbours (a quarter second apart at least). */
export function moveShot(shots: readonly H3Shot[], index: number, at: number, seconds: number): H3Shot[] {
  if (index <= 0) return [...shots]
  const before = shots[index - 1]!.at + 0.25
  const after = (shots[index + 1]?.at ?? seconds) - 0.25
  const clamped = Math.round(Math.min(Math.max(at, before), Math.max(before, after)) * 100) / 100
  return shots.map((shot, i) => i === index ? { ...shot, at: clamped } : shot)
}

/** The start and end (seconds) of a shot inside a clip. */
export function shotSpan(shots: readonly H3Shot[], index: number, seconds: number): { from: number; to: number } {
  return { from: index === 0 ? 0 : shots[index]?.at ?? 0, to: shots[index + 1]?.at ?? seconds }
}

/** A line with defaults for the next speaker. */
export function newLine(speaker: string, shot: number): H3Line {
  return { id: newId(), speaker, language: 'English', words: '', shot, voiceover: false }
}

/** The next free speaker id: S1, S2… */
export function nextSpeaker(ids: readonly string[]): string {
  let n = ids.length + 1
  while (ids.includes(`S${n}`)) n++
  return `S${n}`
}
