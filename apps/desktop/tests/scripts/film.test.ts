import { test } from 'bun:test'
import type { ScriptsItem } from '../../src/plugins/video/scripts/contracts/types.ts'
import { DEFAULT_FILM, filmClips } from '../../src/plugins/video/scripts/server/stitch.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const take = (id: string, frames = 226) => ({ id, kind: 'take', state: 'ready', media: { type: 'video', frames, fps: 24 } }) as unknown as ScriptsItem

test('the film cuts inside a scene, dissolves between scenes, and a continued shot cuts without its repeated first frame', () => {
  const clips = filmClips([
    { take: take('a'), scene: 's1', continues: false },
    { take: take('b'), scene: 's1', continues: false },
    { take: take('c'), scene: 's1', continues: true },
    { take: take('d'), scene: 's2', continues: false },
  ] as never, DEFAULT_FILM)
  assert(clips.length === 4 && !clips[0]!.transition, JSON.stringify(clips[0]))
  assert(clips[1]!.transition === 'cut', JSON.stringify(clips[1]))
  assert(clips[2]!.transition === 'cut' && clips[2]!.trimStartFrames === 1, JSON.stringify(clips[2]))
  assert(clips[3]!.transition === 'dissolve' && clips[3]!.overlapFrames === 12, JSON.stringify(clips[3]))
  const dipped = filmClips([{ take: take('a'), scene: 's1', continues: false }, { take: take('b', 8), scene: 's2', continues: false }] as never, { within: 'cut', between: 'dip', overlapFrames: 24 })
  assert(dipped[1]!.transition === 'dip' && dipped[1]!.overlapFrames === 6, 'a dip shorter than a short clip')
})

test('a continued take is trimmed by the frames it was recorded with', () => {
  const continued = { ...take('c'), recipe: { continued: { take: 'b', rev: 1, frames: 22 } } } as unknown as ScriptsItem
  const viaBasis = { ...take('d'), basis: { continued: { take: 'c', rev: 1, frames: 10 } } } as unknown as ScriptsItem
  const clips = filmClips([
    { take: take('a'), scene: 's1', continues: false },
    { take: continued, scene: 's1', continues: true },
    { take: viaBasis, scene: 's1', continues: true },
    { take: take('e'), scene: 's1', continues: true },
  ] as never, DEFAULT_FILM)
  assert(clips[1]!.transition === 'cut' && clips[1]!.trimStartFrames === 22, JSON.stringify(clips[1]))
  assert(clips[2]!.transition === 'cut' && clips[2]!.trimStartFrames === 10, JSON.stringify(clips[2]))
  assert(clips[3]!.transition === 'cut' && clips[3]!.trimStartFrames === 1, JSON.stringify(clips[3]))
})

test('a continuous script joins inside a scene by cuts even when the settings dissolve', () => {
  const pieces = [
    { take: take('a'), scene: 's1', continues: false },
    { take: take('b'), scene: 's1', continues: false },
    { take: take('c'), scene: 's2', continues: false },
  ] as never
  const settings = { within: 'dissolve', between: 'dissolve', overlapFrames: 12 } as const
  const shots = filmClips(pieces, settings)
  assert(shots[1]!.transition === 'dissolve', JSON.stringify(shots[1]))
  const continuous = filmClips(pieces, settings, 'continuous')
  assert(continuous[1]!.transition === 'cut' && !continuous[1]!.overlapFrames, JSON.stringify(continuous[1]))
  assert(continuous[2]!.transition === 'dissolve' && continuous[2]!.overlapFrames === 12, JSON.stringify(continuous[2]))
})
