import type { Framing, ItemCheck, ScriptsSession, StateSnapshot } from '../contracts/types'

/** How many times a shot is remade after a bad verdict before the drive gives up and asks for a change of words. */
export const CHECK_TRIES = 2

/** How many people a shot's start shows: the characters present and not offscreen. */
export function expectedPeople(session: Pick<ScriptsSession, 'entities'>, state: StateSnapshot): number {
  let count = 0
  for (const entity of session.entities) {
    if (entity.kind !== 'character') continue
    const one = state[entity.id]
    if (one?.present && !one.offscreen) count++
  }
  return count
}

/** What a shot's framing can show: the people count it may hold, and whether a partial body is expected. */
export type PeopleExpectation = { min: number; max: number; partial: boolean }

/**
 * What the framing of a shot can show, from the people on screen at its start and end. A wide or full shot shows everyone
 * it states (someone entering or leaving makes the range); a medium may hide one behind another body; a close-up or insert may
 * show only a face, hands or a detail, so it only fails on extra people. This keeps an insert or an explicit close-up from
 * failing a count it can never meet.
 */
export function expectationsOf(session: Pick<ScriptsSession, 'entities'>, start: StateSnapshot, end: StateSnapshot, framing: Framing): PeopleExpectation {
  const atStart = expectedPeople(session, start)
  const atEnd = expectedPeople(session, end)
  const max = Math.max(atStart, atEnd)
  if (!max) return { min: 0, max: 0, partial: false }
  const close = framing === 'close' || framing === 'extreme-close'
  const wide = framing === 'wide' || framing === 'full'
  const min = close ? 0 : wide ? Math.min(atStart, atEnd) : Math.max(0, Math.min(atStart, atEnd) - (max > 1 ? 1 : 0))
  return { min, max, partial: !wide }
}

/** One sampled frame's reading: the people vision counted (null: not counted) and its mean brightness. */
export type CheckFrame = { at: number; people: number | null; luminance: number }

/**
 * The rules' verdict on a take from frames read out of it: its people count inside what its framing can show, and its picture
 * not going dark. A frame whose people could not be counted is skipped. A count over the maximum is always a problem (an extra
 * person or a second copy of someone); a count under the minimum only in a shot whose framing shows whole people.
 */
export function takeCheck(expected: PeopleExpectation, frames: readonly CheckFrame[], now: number): ItemCheck {
  const problems: string[] = []
  const counted = frames.filter((frame): frame is CheckFrame & { people: number } => frame.people !== null)
  const over = counted.filter((frame) => frame.people > expected.max)
  const under = counted.filter((frame) => frame.people < expected.min)
  const exact = expected.min === expected.max && !expected.partial
  const report = (frame: CheckFrame & { people: number }, what: 'at most' | 'at least') => exact
    ? `${frame.people} ${frame.people === 1 ? 'person' : 'people'} at ${frame.at.toFixed(1)} s, ${expected.max} expected`
    : `${frame.people} ${frame.people === 1 ? 'person' : 'people'} at ${frame.at.toFixed(1)} s, ${what} ${what === 'at most' ? expected.max : expected.min} expected`
  for (const frame of [over[0], over.at(-1)].filter((one, at, all) => one && all.indexOf(one) === at)) problems.push(report(frame!, 'at most'))
  for (const frame of [under[0], under.at(-1)].filter((one, at, all) => one && all.indexOf(one) === at)) problems.push(report(frame!, 'at least'))
  if (expected.partial && expected.max === 1 && over.length) problems.push('a second person is on screen where only one is in the shot')
  const start = frames[0]?.luminance ?? 0
  const dark = frames.find((frame) => frame.at > 1 && (frame.luminance < 0.35 * start || frame.luminance < 0.02))
  if (dark) problems.push(`the picture goes dark at ${dark.at} s`)
  const ok = !problems.length
  return {
    by: 'rules', ok, problems, at: now, rules: { ok, problems },
    signals: { frames: frames.length, counted: counted.length, people: counted.map((frame) => frame.people), expected, ...dark ? { darkAt: dark.at } : {} },
  }
}

/**
 * The rules' verdict on a picture or a take against one exact number of people, kept for callers that know the count itself.
 */
export function peopleCheck(expected: number, frames: readonly CheckFrame[], now: number): ItemCheck {
  return takeCheck({ min: expected, max: expected, partial: false }, frames, now)
}

const people = (count: number) => `${count} ${count === 1 ? 'person' : 'people'}`

/**
 * The rules' verdict on one picture counted by vision (a composed frame, a take's last frame): more people than its state and framing
 * can show is a problem with the numbers ("2 people expected, 3 found"); fewer is only noted, since a small or dark figure is easily
 * missed. `counts` keeps every count made (the first, then the redo's).
 */
export function peopleCheckOf(expected: PeopleExpectation, count: number, counts: readonly number[], now: number, exact = false): ItemCheck {
  const over = count > expected.max
  const under = count < expected.min
  // a reference drawing shows exactly its people: under is as wrong as over
  if (exact && (over || under)) {
    const problems = [`${expected.max === 1 ? 'one person' : 'nobody'} expected, ${people(count)} found`]
    return { by: 'rules', ok: false, problems, at: now, rules: { ok: false, problems }, signals: { frames: 1, counted: 1, people: [...counts], expected } }
  }
  const wanted = expected.min === expected.max ? people(expected.max) : `${expected.min} to ${expected.max} people`
  const problems = over ? [`${wanted} expected, ${people(count)} found`] : under ? [`${wanted} expected, ${people(count)} found (only noted: a small or dark figure is easily missed)`] : []
  return {
    by: 'rules', ok: !over, problems, at: now, rules: { ok: !over, problems },
    signals: { frames: 1, counted: 1, people: [...counts], expected },
  }
}
