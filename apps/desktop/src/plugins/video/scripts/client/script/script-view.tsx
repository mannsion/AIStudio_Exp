/*
 * The Script view: the whole script as a page, scene after scene, each with its prose and its shots. Blocks span the
 * width; only the prose is held to a reading line. The scroll place is remembered per session, and the selected shot is scrolled
 * into view when it changes (from the Outline or another view).
 */
import { FileText } from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { Button } from '~/components/ui/button'
import { EmptyState } from '~/components/ui/empty-state'
import { usePluginHost } from '~/lib/plugins/host/context'
import { prefillScriptsAgent } from '../agent/draft'
import { AddSceneButton } from './add-buttons'
import { SceneBlock } from './scene-block'
import { useRemembered, useScripts, useSelectedShot } from '../state/hooks'

/** Fallback of the remembered scroll place (module level so the hook sees one value). */
const NO_SCROLL = 0

export function ScriptView() {
  const host = usePluginHost()
  const { session, derived, actions } = useScripts()
  const [selected] = useSelectedShot()
  const [scroll, setScroll] = useRemembered('script.scroll', NO_SCROLL)
  const box = useRef<HTMLDivElement>(null)
  const restored = useRef(false)
  const lastSelected = useRef(selected)
  const timer = useRef<number | undefined>(undefined)

  // Back to where the reader was, once, when the first content is there.
  useLayoutEffect(() => {
    if (restored.current || !session || !box.current) return
    restored.current = true
    box.current.scrollTop = scroll
  }, [session, scroll])

  // A shot selected elsewhere comes into view (not on first render: the remembered place wins then).
  useEffect(() => {
    if (selected === lastSelected.current) return
    lastSelected.current = selected
    if (!selected) return
    box.current?.querySelector(`[data-shot="${CSS.escape(selected)}"]`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [selected])

  useEffect(() => () => window.clearTimeout(timer.current), [])

  // Saved a moment after the scrolling stops, never on every scroll event.
  const onScroll = () => {
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => { if (box.current) setScroll(Math.round(box.current.scrollTop)) }, 400)
  }

  const scenes = useMemo(() => (session?.scenes ?? []).map((scene) => ({
    scene,
    shots: (session?.shots ?? []).filter((shot) => shot.scene === scene.id).flatMap((shot) => derived.get(shot.id) ?? []),
  })), [session?.scenes, session?.shots, derived])

  if (!session) return null

  const addScene = (index: number) => void actions.change({ type: 'scene.add', scene: { title: `Scene ${index + 1}` }, index })

  if (session.scenes.length === 0) {
    return (
      <div className="p-6">
        <EmptyState
          icon={FileText}
          title="No script yet"
          action={
            <div className="flex gap-2">
              <Button onClick={() => { host.docks.open('right'); prefillScriptsAgent('Write the script: ') }}>Ask Bit to write the script</Button>
              <Button variant="outline" onClick={() => addScene(0)}>Add a scene</Button>
            </div>
          }
        >
          Tell Bit what the video is about, or start with a scene of your own.
        </EmptyState>
      </div>
    )
  }

  return (
    <div ref={box} onScroll={onScroll} className="@container h-full overflow-y-auto px-4 py-3">
      <div className="space-y-4">
        {scenes.map(({ scene, shots }, index) => (
          <div key={scene.id}>
            <SceneBlock scene={scene} number={index + 1} shots={shots} />
            <AddSceneButton onAdd={() => addScene(index + 1)} />
          </div>
        ))}
      </div>
    </div>
  )
}
