import { Clapperboard } from 'lucide-react'
import { EmptyState } from '~/components/ui/empty-state'
import { EventList } from '../kit/event-editor'
import { StateTable } from '../kit/state-table'
import { useDerived, useScripts, useSelectedShot } from '../state/hooks'
import { CameraRow } from './camera-row'
import { FocusHeader, RerunButton } from './header'
import { InputsPanel } from './inputs-panel'
import { PromptPanel } from './prompt-panel'
import { Section } from './section'
import { ShotLoras } from './shot-loras'
import { TakesPanel } from './takes-panel'

/** The problems the rules found in this shot as a whole, each with how to fix it. */
function Problems({ shotId }: { shotId: string }) {
  const derived = useDerived(shotId)
  // Problems about one action or line show under its row in the event list; the rest are listed here.
  const problems = derived?.problems.filter((problem) => problem.event === null) ?? []
  if (!problems.length) return null
  return <Section id="problems" title="Problems">
    <ul className="space-y-1">
      {problems.map((problem, index) => <li key={index} role="alert"
        className={problem.level === 'error' ? 'rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-small text-destructive' : 'rounded-md border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-small text-amber-700 dark:text-amber-400'}>
        {problem.message} <span className="opacity-80">{problem.fix}</span>
      </li>)}
    </ul>
  </Section>
}

/** One shot's take review: the take and what happened to it on the left; what the next take is made from, all editable, on the right. */
export function ShotFocus() {
  const { session } = useScripts()
  const [shotId] = useSelectedShot()
  const derived = useDerived(shotId)
  if (!session || !shotId || !derived) {
    return <EmptyState icon={Clapperboard} title="No shot selected" className="m-4">Pick a shot in the outline or on the Shots board to see it whole.</EmptyState>
  }
  return <div className="@container flex h-full min-h-0 flex-col">
    <FocusHeader shotId={shotId} />
    <div className="min-h-0 flex-1 overflow-y-auto p-3">
      <div className="grid grid-cols-1 gap-4 @5xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <div className="min-w-0 space-y-4">
          <TakesPanel key={shotId} shotId={shotId} />
        </div>
        <div className="min-w-0 space-y-4">
          <Section id="made-from" title="Made from"><InputsPanel shotId={shotId} /></Section>
          <Section id="loras" title="LoRAs"><ShotLoras shotId={shotId} /></Section>
          <Section id="happens" title="What happens"><EventList shotId={shotId} /></Section>
          <Section id="camera" title="Camera"><CameraRow shotId={shotId} /></Section>
          <Section id="start-end" title="Start and end"><StateTable session={session} start={derived.states.start} end={derived.states.end} /></Section>
          <Problems shotId={shotId} />
          <Section id="prompt" title="Prompt"><PromptPanel shotId={shotId} /></Section>
          <RerunButton shotId={shotId} label="Rerun with these" />
        </div>
      </div>
    </div>
  </div>
}
