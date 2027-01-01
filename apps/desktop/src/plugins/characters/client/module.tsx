import { useQueries, useQuery } from '@tanstack/react-query'
import { Circle, CircleAlert, CircleCheck, CircleDashed, CircleX, ExternalLink, LoaderCircle, Pencil, PersonStanding, Plus, Trash2, type LucideIcon } from 'lucide-react'
import { useMemo } from 'react'
import { useMenuDialog } from '~/components/tree/menu-dialog'
import type { TreeNode } from '~/components/tree/types'
import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { usePluginDocks, usePluginHost, usePluginHostSelector, usePluginWorkspace } from '~/lib/plugins/host/context'
import { defineTabLabel } from '~/lib/plugins/tab-label'
import { STAGE_LABELS, STAGES, type CharacterSummary, type StageBadge, type StageId } from '../contracts/types'
import { BADGE_LABELS, doneCount, isBusy, runProgress } from '../domain/view'
import { DeleteCharacterDialog, NewCharacterDialog, RenameCharacterDialog } from './dialogs'
import { CharactersHomeDock } from './agent/home-dock'
import { useCharactersFocus } from './agent/focus'
import { CharactersHome } from './home'
import { characterIdOf, characterPage, CHARACTERS_HOME, isStage, remembered } from './paths'
import { listQuery, liveQuery } from './queries'
import { CharacterInspector } from './studio/inspector'
import { CharacterStudio } from './studio/studio-page'

/** Tree item ids: a character `c:<id>`, one of its stages `s:<id>:<stage>`. */
const CHARACTER = 'c:'
const STAGE = 's:'

const STAGE_GLYPH: Record<StageBadge, LucideIcon> = {
  empty: Circle, queued: CircleDashed, running: LoaderCircle, done: CircleCheck, stale: CircleAlert, failed: CircleX,
}

function parseItem(itemId: string | null): { id: string; stage: StageId | null } | null {
  if (itemId?.startsWith(CHARACTER)) return { id: itemId.slice(CHARACTER.length), stage: null }
  if (itemId?.startsWith(STAGE)) {
    const rest = itemId.slice(STAGE.length)
    const at = rest.lastIndexOf(':')
    const stage = rest.slice(at + 1)
    return at > 0 && isStage(stage) ? { id: rest.slice(0, at), stage } : null
  }
  return null
}

/** The tree's view of one character: name, stage states and, for the working stage, how far it is. */
type Shown = { id: string; name: string; stages: Record<StageId, StageBadge>; percent: Partial<Record<StageId, number>> }

function characterNode(item: Shown): TreeNode {
  const busy = isBusy(item.stages)
  return {
    id: `${CHARACTER}${item.id}`, label: item.name, glyph: PersonStanding, searchText: item.name,
    badge: `${doneCount(item.stages)}/${STAGES.length}`, ...busy ? { marker: 'Working' } : {},
    children: STAGES.map((stage, index) => {
      const state = item.stages[stage]
      const percent = item.percent[stage]
      return {
        id: `${STAGE}${item.id}:${stage}`, label: STAGE_LABELS[stage], glyph: STAGE_GLYPH[state], rank: index, muted: state === 'empty',
        searchText: `${item.name} ${STAGE_LABELS[stage]}`,
        ...state === 'running' ? { badge: percent === undefined ? 'Working' : `${percent}%` } : state === 'empty' ? {} : { badge: BADGE_LABELS[state] },
      }
    }),
  }
}

/** The plugin's place in the workspace tree (Characters › each character › its ten stages), the right dock (the studio's inspector, or Bit alone on the home page) and where the user is, for Bit. */
function Contributions() {
  const host = usePluginHost()
  const workspace = usePluginHostSelector((state) => state.workspace)
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const openId = characterIdOf(pathname)
  const selectedStage = usePluginHostSelector((state) => openId ? state.remembered[remembered.stage(openId)] ?? 'design' : null)
  const dialogs = useMenuDialog()
  const list = useQuery({ ...listQuery(), enabled: Boolean(workspace) })
  usePluginDocks(useMemo(() => ({ right: openId ? <CharacterInspector /> : <CharactersHomeDock /> }), [Boolean(openId)])) // eslint-disable-line react-hooks/exhaustive-deps
  // the working characters' live state, for the percent on their working stage
  const working = (list.data ?? []).filter((item) => isBusy(item.stages)).map((item) => item.id)
  const percents = useQueries({
    queries: working.map((id) => liveQuery(id)),
    combine: (results) => JSON.stringify(results.map((result) => {
      const run = result.data?.run
      const progress = run ? runProgress(run) : null
      return run && progress !== null ? [result.data!.characterId, run.stage, Math.round(progress * 100)] : null
    })),
  })
  // only what the tree shows decides when it is published again
  const shown = JSON.stringify((list.data ?? []).map((item: CharacterSummary) => [item.id, item.name, item.stages]))
  const items = useMemo<TreeNode[]>(() => {
    const percent = new Map<string, Partial<Record<StageId, number>>>()
    for (const entry of JSON.parse(percents) as ([string, StageId, number] | null)[]) if (entry) percent.set(entry[0], { [entry[1]]: entry[2] })
    return (JSON.parse(shown) as [string, string, Record<StageId, StageBadge>][]).map(([id, name, stages]) => characterNode({ id, name, stages, percent: percent.get(id) ?? {} }))
  }, [shown, percents])
  const names = useMemo(() => new Map((JSON.parse(shown) as [string, string][]).map(([id, name]) => [id, name])), [shown])
  // where the user is, for Bit's one conversation
  useCharactersFocus(workspace?.storeId ?? null, openId, openId ? names.get(openId) : undefined, openId && selectedStage && isStage(selectedStage) ? selectedStage : null)
  const selected = openId ? selectedStage && isStage(selectedStage) ? `${STAGE}${openId}:${selectedStage}` : `${CHARACTER}${openId}` : null
  usePluginWorkspace(useMemo(() => ({
    items, selected,
    open: (itemId: string | null) => {
      const item = parseItem(itemId)
      if (!item) return void host.navigation.open(CHARACTERS_HOME)
      if (item.stage) host.state.remember(remembered.stage(item.id), item.stage)
      void host.navigation.open(characterPage(item.id))
    },
    menu: (itemId: string | null) => {
      if (itemId === null) return [{ label: 'New character', icon: Plus, quick: true, onSelect: () => dialogs.show((close) => <NewCharacterDialog onClose={close} />) }]
      const item = parseItem(itemId)
      if (!item || item.stage) return []
      const name = names.get(item.id) ?? 'this character'
      return [
        { label: 'Open', icon: ExternalLink, onSelect: () => void host.navigation.open(characterPage(item.id)) },
        { label: 'Rename', icon: Pencil, onSelect: () => dialogs.show((close) => <RenameCharacterDialog id={item.id} name={name} onClose={close} />) },
        { label: 'Delete…', icon: Trash2, destructive: true, onSelect: () => dialogs.show((close) => <DeleteCharacterDialog id={item.id} name={name} onClose={close} />) },
      ]
    },
  }), [host, items, selected, dialogs.show, names]))
  return <>{dialogs.dialog}</>
}

function useCharacterName(id: string): string | undefined {
  return useQuery(listQuery()).data?.find((item) => item.id === id)?.name
}

const CharactersTabLabel = defineTabLabel([
  { match: (path) => characterIdOf(path.split('?')[0]!), useName: useCharacterName, fallback: 'Character' },
], 'Characters')

export const charactersPlugin: PluginClientModule = {
  id: 'characters', icon: PersonStanding, TabLabel: CharactersTabLabel, Contributions,
  routes: [
    { path: CHARACTERS_HOME, Component: CharactersHome },
    { path: `${CHARACTERS_HOME}/$characterId`, Component: CharacterStudio },
  ],
}

