/*
 * One scene in the Script view: its heading line ("2 · The diner, booth by the window — night": title, place and time edited in
 * place), its prose with the World's names as chips, then its shot blocks with a thin "+ Add shot" between them.
 */
import { Clapperboard } from 'lucide-react'
import { memo, useMemo } from 'react'
import { Button } from '~/components/ui/button'
import { Combobox } from '~/components/ui/combobox'
import { ErrorBoundary } from '~/components/ui/error-boundary'
import { InlineName } from '~/components/ui/inline-name'
import { Input } from '~/components/ui/input'
import { useDraftText } from '~/lib/hooks/use-draft'
import { plural } from '~/lib/format'
import { usePluginHost } from '~/lib/plugins/host/context'
import { prefillScriptsAgent } from '../agent/draft'
import type { Scene } from '../../contracts/types'
import type { DerivedShot } from '../../domain/derive'
import { conditionsWords } from '../../domain/conditions'
import { EntityText } from '../kit/entity-text'
import { useScripts } from '../state/hooks'
import { AddShotButton } from './add-buttons'
import { ShotBlock } from './shot-block'

const NO_PLACE = '__no-place'

function TimeField({ sceneId, time }: { sceneId: string; time: string }) {
  const { actions } = useScripts()
  const draft = useDraftText(time, (value) => void actions.change({ type: 'scene.update', id: sceneId, patch: { time: value.trim() } }))
  return (
    <Input
      aria-label="Time of the scene"
      placeholder="time"
      value={draft.value}
      onChange={(event) => draft.onChange(event.target.value)}
      onFocus={draft.onFocus}
      onBlur={draft.onBlur}
      className="h-7 w-36 px-2 text-small"
    />
  )
}

export const SceneBlock = memo(function SceneBlock({ scene, number, shots }: { scene: Scene; number: number; shots: DerivedShot[] }) {
  const { session, actions } = useScripts()
  const host = usePluginHost()
  const places = useMemo(
    () => [{ value: NO_PLACE, label: 'No place' }, ...(session?.entities ?? []).filter((entity) => entity.kind === 'place').map((entity) => ({ value: entity.id, label: entity.name }))],
    [session?.entities],
  )
  const seconds = shots.reduce((sum, derived) => sum + derived.shot.seconds, 0)
  const addShot = (index: number) => void actions.change({ type: 'shot.add', shot: { scene: scene.id }, index })

  return (
    <section data-scene={scene.id} aria-label={`Scene ${number}`} className="space-y-2">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="text-ui font-semibold text-muted-foreground tabular-nums">{number} ·</span>
        <InlineName
          value={scene.title}
          ariaLabel="Scene title"
          onRename={(title) => actions.change({ type: 'scene.update', id: scene.id, patch: { title } })}
          className="text-base font-semibold"
        />
        <div className="w-48">
          <Combobox
            aria-label="Place of the scene"
            className="h-7 text-small"
            value={scene.place ?? NO_PLACE}
            options={places}
            placeholder="Place"
            searchPlaceholder="Find a place…"
            onChange={(value) => void actions.change({ type: 'scene.update', id: scene.id, patch: { place: value === NO_PLACE ? null : value } })}
          />
        </div>
        <span className="text-muted-foreground">—</span>
        <TimeField sceneId={scene.id} time={scene.time ?? ''} />
      </div>
      <div className="flex items-center gap-2 text-small text-muted-foreground">
        <span className="tabular-nums">{shots.length === 0 ? 'No shots yet' : `${plural(shots.length, 'shot')} · ${seconds} s`}</span>
        <span className="max-w-[34ch] truncate" title={conditionsWords(scene)}>{conditionsWords(scene)}</span>
        <Button variant="ghost" size="xs" aria-label={`Make scene ${number}`} title="Put a request for this scene in Bit's composer"
          onClick={() => { host.docks.open('right'); prefillScriptsAgent(`Make scene ${number}: `) }}>
          <Clapperboard className="size-3.5" aria-hidden />Make this scene
        </Button>
      </div>
      <div className="max-w-[72ch]">
        <EntityText
          value={scene.prose}
          ariaLabel="Scene prose"
          placeholder="What happens in this scene? Type @ to name someone or something."
          onCommit={(prose) => void actions.change({ type: 'scene.update', id: scene.id, patch: { prose } })}
        />
      </div>
      <div className="space-y-0.5">
        {shots.map((derived, index) => (
          <div key={derived.shot.id}>
            <AddShotButton onAdd={() => addShot(index)} />
            <ErrorBoundary label={`Shot ${derived.number}`} variant="banner" resetKey={derived}><ShotBlock derived={derived} /></ErrorBoundary>
          </div>
        ))}
        <AddShotButton onAdd={() => addShot(shots.length)} />
      </div>
    </section>
  )
})
