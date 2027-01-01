import { emptyPerson, type Person, type Point } from './model'

type Xy = readonly [number, number]
type Body = { neck: Xy; nose: Xy; rs: Xy; re: Xy; rw: Xy; ls: Xy; le: Xy; lw: Xy; rh: Xy; rk: Xy; ra: Xy; lh: Xy; lk: Xy; la: Xy }

/**
 * Figures are in height units: x from the figure's centre line, y from the top of the head, a standing figure being 1 tall. Eyes and
 * ears follow the nose. "r_" is the figure's own right (the viewer's left in a front view, so a smaller x).
 */
function figure(b: Body): Person {
  const person = emptyPerson()
  const at = (i: number, [x, y]: Xy) => { person.joints[i] = { x, y } }
  at(0, b.nose); at(1, b.neck)
  at(2, b.rs); at(3, b.re); at(4, b.rw); at(5, b.ls); at(6, b.le); at(7, b.lw)
  at(8, b.rh); at(9, b.rk); at(10, b.ra); at(11, b.lh); at(12, b.lk); at(13, b.la)
  const [nx, ny] = b.nose
  at(14, [nx - 0.015, ny - 0.016]); at(15, [nx + 0.015, ny - 0.016]); at(16, [nx - 0.036, ny + 0.012]); at(17, [nx + 0.036, ny + 0.012])
  return person
}

/** A figure given its right half and mirrored for the left (x → -x). */
function symmetric(b: { neck: Xy; nose: Xy; rs: Xy; re: Xy; rw: Xy; rh: Xy; rk: Xy; ra: Xy }): Body {
  const m = ([x, y]: Xy): Xy => [-x, y]
  return { neck: b.neck, nose: b.nose, rs: b.rs, re: b.re, rw: b.rw, ls: m(b.rs), le: m(b.re), lw: m(b.rw), rh: b.rh, rk: b.rk, ra: b.ra, lh: m(b.rh), lk: m(b.rk), la: m(b.ra) }
}

const STAND: Body = symmetric({ nose: [0, 0.06], neck: [0, 0.17], rs: [-0.09, 0.19], re: [-0.11, 0.36], rw: [-0.12, 0.52], rh: [-0.05, 0.53], rk: [-0.055, 0.74], ra: [-0.06, 0.95] })

const walk: Body = {
  ...STAND, re: [-0.1, 0.36], rw: [-0.09, 0.5], le: [0.12, 0.36], lw: [0.14, 0.51],
  rk: [-0.08, 0.73], ra: [-0.14, 0.95], lk: [0.06, 0.72], la: [0.1, 0.92],
}

const BODIES: Record<string, { label: string; body: Body }> = {
  stand: { label: 'Stand', body: STAND },
  't-pose': { label: 'T-pose', body: { ...STAND, re: [-0.27, 0.19], rw: [-0.44, 0.19], le: [0.27, 0.19], lw: [0.44, 0.19] } },
  'walk-1': { label: 'Walk, step 1', body: walk },
  'walk-2': { label: 'Walk, step 2', body: { ...STAND, re: [-0.12, 0.36], rw: [-0.14, 0.51], le: [0.1, 0.36], lw: [0.09, 0.5], rk: [-0.06, 0.72], ra: [-0.1, 0.92], lk: [0.08, 0.73], la: [0.14, 0.95] } },
  run: {
    label: 'Run',
    body: {
      nose: [0.03, 0.08], neck: [0.02, 0.18], rs: [-0.07, 0.2], re: [-0.14, 0.3], rw: [-0.06, 0.24], ls: [0.11, 0.2], le: [0.14, 0.34], lw: [0.2, 0.45],
      rh: [-0.04, 0.54], rk: [-0.1, 0.66], ra: [-0.06, 0.8], lh: [0.06, 0.54], lk: [0.06, 0.75], la: [0.13, 0.94],
    },
  },
  sit: {
    label: 'Sit',
    body: symmetric({ nose: [0, 0.14], neck: [0, 0.25], rs: [-0.09, 0.27], re: [-0.11, 0.43], rw: [-0.07, 0.57], rh: [-0.05, 0.62], rk: [-0.1, 0.72], ra: [-0.08, 0.95] }),
  },
  kneel: {
    label: 'Kneel',
    body: {
      nose: [0, 0.14], neck: [0, 0.25], rs: [-0.09, 0.27], re: [-0.11, 0.43], rw: [-0.07, 0.57], ls: [0.09, 0.27], le: [0.11, 0.43], lw: [0.07, 0.57],
      rh: [-0.05, 0.62], rk: [-0.07, 0.8], ra: [-0.08, 0.98], lh: [0.05, 0.62], lk: [0.13, 0.74], la: [0.12, 0.97],
    },
  },
  wave: { label: 'Wave', body: { ...STAND, re: [-0.17, 0.15], rw: [-0.14, 0.01] } },
  'arms-up': { label: 'Arms up', body: { ...STAND, re: [-0.13, 0.06], rw: [-0.1, -0.08], le: [0.13, 0.06], lw: [0.1, -0.08] } },
  point: { label: 'Point', body: { ...STAND, re: [-0.22, 0.22], rw: [-0.38, 0.24] } },
  jump: {
    label: 'Jump',
    body: symmetric({ nose: [0, 0.03], neck: [0, 0.14], rs: [-0.09, 0.16], re: [-0.2, 0.1], rw: [-0.28, -0.02], rh: [-0.05, 0.5], rk: [-0.1, 0.64], ra: [-0.07, 0.8] }),
  },
  fight: {
    label: 'Fight stance',
    body: {
      nose: [0, 0.07], neck: [0, 0.18], rs: [-0.09, 0.2], re: [-0.12, 0.34], rw: [-0.06, 0.22], ls: [0.09, 0.2], le: [0.14, 0.32], lw: [0.1, 0.2],
      rh: [-0.05, 0.55], rk: [-0.12, 0.75], ra: [-0.17, 0.95], lh: [0.05, 0.55], lk: [0.1, 0.73], la: [0.15, 0.95],
    },
  },
  lean: {
    label: 'Lean',
    body: {
      ...STAND, nose: [0.12, 0.09], neck: [0.07, 0.18], rs: [-0.02, 0.2], re: [-0.03, 0.36], rw: [-0.02, 0.52], ls: [0.16, 0.2], le: [0.17, 0.37], lw: [0.18, 0.53],
    },
  },
  crouch: {
    label: 'Crouch',
    body: symmetric({ nose: [0, 0.19], neck: [0, 0.3], rs: [-0.09, 0.32], re: [-0.13, 0.5], rw: [-0.12, 0.7], rh: [-0.06, 0.66], rk: [-0.13, 0.78], ra: [-0.09, 0.95] }),
  },
}

export const PRESETS: readonly { id: string; label: string }[] = Object.entries(BODIES).map(([id, { label }]) => ({ id, label }))

export type PresetId = string

export type Placement = {
  /** Where the figure's centre goes, in canvas units (default the middle). */
  at?: Point
  /** The figure's height as a share of the canvas height (default 0.7). */
  height?: number
  /** The canvas width over its height, so a figure keeps its proportions (default 1). */
  aspect?: number
}

/** A preset as a person, placed. Unknown ids give the standing figure. */
export function presetPerson(id: PresetId, { at = { x: 0.5, y: 0.5 }, height = 0.7, aspect = 1 }: Placement = {}): Person {
  const body = (BODIES[id] ?? BODIES.stand!).body
  const person = figure(body)
  return { joints: person.joints.map((p) => (p ? { x: at.x + p.x * height / aspect, y: at.y + (p.y - 0.5) * height } : null)) }
}
