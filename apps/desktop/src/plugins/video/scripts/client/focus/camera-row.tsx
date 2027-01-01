import { type ReactNode, useMemo } from 'react'
import { Combobox } from '~/components/ui/combobox'
import { NumberBox } from '~/components/ui/number-input'
import { Segmented } from '~/components/ui/segmented'
import { Select } from '~/components/ui/select'
import { Switch } from '~/components/ui/switch'
import { limitsWhy, secondsLabel, useVideoLimits } from '~/lib/video/h3-limits'
import type { Camera, CameraAngle, CameraHeight, CameraMove, Framing, Shot, ShotModel } from '../../contracts/types'
import { useDerived, useScripts } from '../state/hooks'

const ANGLES: [CameraAngle, string][] = [
  ['front', 'Front'], ['three-quarter', 'Three-quarter'], ['side', 'Side'], ['back', 'From behind'], ['over-shoulder', 'Over the shoulder'], ['top', 'From above'], ['low', 'From below'],
]
const HEIGHTS: [CameraHeight, string][] = [['low', 'Low'], ['eye', 'Eye level'], ['high', 'High']]
const FRAMINGS: [Framing, string][] = [['wide', 'Wide'], ['full', 'Full body'], ['medium', 'Medium'], ['close', 'Close-up'], ['extreme-close', 'Extreme close-up']]
const MOVES: [CameraMove, string][] = [
  ['static', 'Holds still'], ['pan-left', 'Pans left'], ['pan-right', 'Pans right'], ['tilt-up', 'Tilts up'], ['tilt-down', 'Tilts down'], ['push-in', 'Pushes in'],
  ['pull-out', 'Pulls out'], ['track-left', 'Tracks left'], ['track-right', 'Tracks right'], ['orbit', 'Orbits'], ['handheld', 'Handheld'],
]
const MODELS: { value: ShotModel; label: string }[] = [{ value: 'auto', label: 'Auto' }, { value: 'references', label: 'References' }, { value: 'frames', label: 'Frames' }]
const MAIN_SIDE = '__main'

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="flex min-w-0 flex-col gap-1 text-[11px] text-muted-foreground"><span>{label}</span>{children}</label>
}

function Choice<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: [T, string][]; onChange: (value: T) => void }) {
  return <Field label={label}>
    <Select aria-label={label} value={value} className="h-8 text-small" onChange={(event) => onChange(event.target.value as T)}>
      {options.map(([key, text]) => <option key={key} value={key}>{text}</option>)}
    </Select>
  </Field>
}

/** The camera, the length and the model of a shot; every choice applies as it is made. */
export function CameraRow({ shotId }: { shotId: string }) {
  const limits = useVideoLimits()
  const { session, actions } = useScripts()
  const derived = useDerived(shotId)
  const shot: Shot | undefined = session?.shots.find((candidate) => candidate.id === shotId)

  // The sides the place has been drawn from (its wide drawings' sides), for "which side of the place the camera stands on".
  const sides = useMemo(() => {
    const place = session?.entities.find((entity) => entity.id === derived?.scene.place)
    const names = new Set<string>()
    for (const appearance of place?.appearances ?? []) for (const drawing of appearance.drawings) if (drawing.side) names.add(drawing.side)
    if (shot?.camera.side) names.add(shot.camera.side)
    return [{ value: MAIN_SIDE, label: 'The main side' }, ...[...names].map((side) => ({ value: side, label: side }))]
  }, [session, derived?.scene.place, shot?.camera.side])

  if (!shot) return null
  const update = (patch: Partial<Shot>) => void actions.change({ type: 'shot.update', id: shot.id, patch })
  const camera = (patch: Partial<Camera>) => update({ camera: { ...shot.camera, ...patch } })

  return <section aria-label="Camera and length" className="space-y-2 rounded-md border border-border/60 bg-muted/20 p-2">
    <div className="grid grid-cols-2 gap-2 @lg:grid-cols-3">
      <Choice label="Angle" value={shot.camera.angle} options={ANGLES} onChange={(angle) => camera({ angle })} />
      <Choice label="Height" value={shot.camera.height} options={HEIGHTS} onChange={(height) => camera({ height })} />
      <Choice label="Framing" value={shot.camera.framing} options={FRAMINGS} onChange={(framing) => camera({ framing })} />
      <Choice label="Move" value={shot.camera.move} options={MOVES} onChange={(move) => camera({ move })} />
      <Field label="Side of the place">
        <Combobox aria-label="Side of the place" value={shot.camera.side ?? MAIN_SIDE} options={sides} className="h-8 text-small"
          onChange={(side) => camera({ side: side === MAIN_SIDE ? null : side })} />
      </Field>
      <Field label={`Length (up to ${secondsLabel(limits.maxSeconds)})`}>
        <NumberBox ariaLabel={`Length in seconds. ${limitsWhy(limits)}`} value={shot.seconds} min={4} max={Math.floor(limits.maxSeconds * 100) / 100} step={1} unit="s" onCommit={(seconds) => update({ seconds })} />
      </Field>
    </div>
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-col gap-1">
        <div className="w-72"><Segmented label="Model" value={shot.model} options={MODELS} onChange={(model) => update({ model })} /></div>
        <p className="text-[11px] text-muted-foreground">Auto: Frames when the shot has a scene drawing to start from, else References</p>
      </div>
      <label className="flex items-center gap-2 text-small">
        <Switch aria-label="Continues the shot before" checked={shot.continues} onCheckedChange={(continues) => update({ continues })} />
        Continues the shot before
      </label>
    </div>
  </section>
}
