import { Eye } from 'lucide-react'
import { useMemo } from 'react'
import { Button } from '~/components/ui/button'
import { useRemembered } from '~/store/app-store'
import { cn } from '~/lib/utils'
import type { VisionBox, VisionKeypoint, VisionPerson, VisionPoint, VisionRecord } from '~/lib/vision/types'
import { VISION_SEEN } from './vision-panel'

/** The layers of the overlay, one remembered value for every viewer ("objects,people,face"; none by default). */
const LAYERS = [
  { id: 'objects', label: 'Objects', hint: 'Object outlines and labels' },
  { id: 'people', label: 'People', hint: 'People and their body points' },
  { id: 'face', label: 'Face/hands', hint: 'Eyes, mouth, face points and hands' },
] as const
type Layer = typeof LAYERS[number]['id']

const REMEMBERED = 'vision.overlay'

function useLayers(): [Set<Layer>, (layer: Layer) => void] {
  const [text, remember] = useRemembered(REMEMBERED, '')
  const on = useMemo(() => new Set(text.split(',').filter((id): id is Layer => LAYERS.some((layer) => layer.id === id))), [text])
  return [on, (layer) => {
    const next = new Set(on)
    if (!next.delete(layer)) next.add(layer)
    remember(LAYERS.filter((entry) => next.has(entry.id)).map((entry) => entry.id).join(','))
  }]
}

/** The overlay's layer switches, for a viewer's toolbar. The choice is remembered and shared by every overlay. */
export function VisionToggles({ className }: { className?: string }) {
  const [on, toggle] = useLayers()
  return <div role="group" aria-label="Vision overlay" className={cn('flex items-center gap-0.5', className)}>
    <Eye className="size-3.5 text-muted-foreground" aria-hidden />
    {LAYERS.map((layer) => <Button key={layer.id} size="xs" variant={on.has(layer.id) ? 'secondary' : 'ghost'} aria-pressed={on.has(layer.id)} title={layer.hint} onClick={() => toggle(layer.id)}>{layer.label}</Button>)}
  </div>
}

const FIT = { contain: 'xMidYMid meet', cover: 'xMidYMid slice', fill: 'none' } as const

/** COCO-17 limbs by point name. */
const LIMBS: [string, string][] = [
  ['left_ear', 'left_eye'], ['left_eye', 'nose'], ['nose', 'right_eye'], ['right_eye', 'right_ear'],
  ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'], ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
  ['left_hip', 'right_hip'], ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'], ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
]

/** iBUG 68: the eye rings, the outer and inner lips (index ranges into the face's landmarks). */
const EYE_RINGS = [[36, 42], [42, 48]] as const
const OUTER_LIP = [48, 60] as const
const INNER_LIP = [60, 68] as const

const path = (points: VisionPoint[], close: boolean) => `M${points.map(([x, y]) => `${x} ${y}`).join('L')}${close ? 'Z' : ''}`
const seen = (point: VisionKeypoint | undefined): point is VisionKeypoint => Boolean(point && point.score >= VISION_SEEN)
const ring = (landmarks: VisionKeypoint[], [from, to]: readonly [number, number]): VisionPoint[] => landmarks.slice(from, to).map((p) => [p.x, p.y])

/**
 * What the vision service found (the picture's `metadata.vision`), drawn over the picture it is placed in: an absolutely positioned SVG filling its parent, which must be the picture's own box. `fit` is how the picture
 * is drawn in that box (object-fit). Draws only the layers switched on in `VisionToggles`; nothing without a ready result.
 */
export function VisionOverlay({ record, fit = 'contain', className }: { record: VisionRecord | null | undefined; fit?: keyof typeof FIT; className?: string }) {
  const [on] = useLayers()
  if (!on.size || record?.state !== 'ready') return null
  const { result } = record
  const { width, height } = result.image
  // sizes in picture units, so a 2K render and a thumbnail draw alike
  const unit = Math.max(width, height) / 800
  const stroke = Math.max(1, unit * 1.5)
  const dot = Math.max(1.5, unit * 2)
  const font = Math.max(8, unit * 11)
  const objects = on.has('objects') ? result.objects : []
  return <svg
    viewBox={`0 0 ${width} ${height}`}
    preserveAspectRatio={FIT[fit]}
    aria-hidden
    className={cn('pointer-events-none absolute inset-0 size-full', className)}
    style={{ pointerEvents: 'none', overflow: 'hidden' }}
    fill="none"
    strokeLinecap="round"
    strokeLinejoin="round"
    strokeWidth={stroke}
  >
    {objects.map((object) => {
      // a person's outline belongs to the People layer
      if (result.people.some((person) => person.object === object.id)) return null
      const [x, y] = [object.box.x, object.box.y]
      const label = `${object.label} ${Math.round(object.score * 100)}`
      return <g key={`o${object.id}`} stroke="var(--ring)">
        {object.polygon?.length ? <path d={path(object.polygon, true)} /> : <Box box={object.box} />}
        <Label x={x} y={y} font={font} text={label} />
      </g>
    })}
    {result.people.map((person) => <Person key={`p${person.id}`} person={person} layers={on} unit={unit} dot={dot} font={font}
      outline={on.has('people') ? result.objects.find((object) => object.id === person.object)?.polygon ?? null : null} />)}
  </svg>
}

function Box({ box }: { box: VisionBox }) {
  return <rect x={box.x} y={box.y} width={box.width} height={box.height} />
}

/** A small tag on a box's top-left corner (halo behind the text so it reads on any picture). */
function Label({ x, y, font, text }: { x: number; y: number; font: number; text: string }) {
  return <text x={x + font * 0.3} y={Math.max(font * 1.1, y - font * 0.3)} fontSize={font} fill="var(--ring)" stroke="rgba(255,255,255,0.85)" strokeWidth={font * 0.25} paintOrder="stroke" style={{ fontFamily: 'inherit' }}>{text}</text>
}

function Person({ person, layers, unit, dot, font, outline }: {
  person: VisionPerson; layers: Set<Layer>; unit: number; dot: number; font: number; outline: VisionPoint[] | null
}) {
  const people = layers.has('people')
  const detail = layers.has('face')
  const body = new Map(person.body.map((point) => [point.name, point]))
  const face = person.face
  const mouthOpen = face?.mouth ? face.mouth.open : 0
  return <g>
    {people ? <g stroke="var(--destructive)" fill="var(--destructive)">
      {outline ? <path d={path(outline, true)} fill="none" /> : <g fill="none"><Box box={person.box} /></g>}
      {LIMBS.map(([a, b]) => {
        const from = body.get(a)
        const to = body.get(b)
        return seen(from) && seen(to) ? <line key={`${a}-${b}`} x1={from.x} y1={from.y} x2={to.x} y2={to.y} /> : null
      })}
      {person.body.filter(seen).map((point) => <circle key={point.name} cx={point.x} cy={point.y} r={dot} stroke="none" />)}
      <Label x={person.box.x} y={person.box.y} font={font} text={`person ${Math.round(person.score * 100)}`} />
    </g> : null}
    {detail ? <g>
      {face ? <g stroke="var(--ring)" fill="var(--ring)">
        {face.landmarks.filter(seen).map((point, index) => <circle key={index} cx={point.x} cy={point.y} r={Math.max(1, dot * 0.5)} stroke="none" opacity="0.7" />)}
        {face.landmarks.length >= 68 ? <g fill="none" strokeWidth={Math.max(1.5, unit * 2)} stroke="var(--destructive)">
          {EYE_RINGS.map((range) => <path key={range[0]} d={path(ring(face.landmarks, range), true)} />)}
          <path d={path(ring(face.landmarks, OUTER_LIP), true)} />
          <path d={path(ring(face.landmarks, INNER_LIP), true)} opacity={mouthOpen > 0.05 ? 1 : 0.4} />
        </g> : <g fill="none" stroke="var(--destructive)">
          {[face.eyes.left, face.eyes.right].map((eye, index) => eye ? <circle key={index} cx={eye[0]} cy={eye[1]} r={dot * 2} /> : null)}
          {face.mouth ? <path d={path([face.mouth.left, face.mouth.center, face.mouth.right], false)} /> : null}
        </g>}
      </g> : null}
      {person.hands.map((hand) => {
        const points = hand.points
        const chains = [1, 5, 9, 13, 17].map((from) => [0, from, from + 1, from + 2, from + 3].map((i) => points[i]))
        return <g key={hand.side} stroke="var(--primary)" fill="var(--primary)">
          {chains.map((chain, index) => chain.every(seen) ? <path key={index} d={path(chain.map((p): VisionPoint => [p.x, p.y]), false)} fill="none" /> : null)}
          {points.filter(seen).map((point, index) => <circle key={index} cx={point.x} cy={point.y} r={Math.max(1, dot * 0.7)} stroke="none" />)}
        </g>
      })}
    </g> : null}
  </g>
}
