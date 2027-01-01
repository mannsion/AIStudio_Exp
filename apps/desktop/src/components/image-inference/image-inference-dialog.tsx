import { useQuery } from '@tanstack/react-query'
import { PictureSetupForm } from '~/components/picture-setup'
import { InfoLine } from '~/components/ui/alert'
import { LoadingLine } from '~/components/ui/empty-state'
import { Modal } from '~/components/ui/modal'
import type { PictureSetup, SetupFieldId, SetupLevel, SetupLevelRef } from '~/lib/picture-setup'
import { workspaceSessionQuery } from '~/lib/workspaces/api'

/**
 * /config of a place that keeps its own image setup (an Image Edit Detail session, a LoRA Forge session): the shared picture-setup
 * form over the place's chain (the workspace's levels for its engine, then its own level), every field set here or inherited,
 * the agent fields (the model's and the LoRAs' cards, the user's prompting words, the LoRA policy) among them. Save stores the
 * place's own level; Cancel drops the changes.
 */
export type ImageConfigSource = {
  id: string
  title: string
  description: string
  /** The engine line the place runs on: its engine is fixed and only the line's models are offered. */
  pinned?: { engine: string; preset: string; title: string }
  /** The chain the place's setup resolves through (lib/picture-setup), top first, with `here` among them: the place's own level. */
  levels: readonly SetupLevel[]
  here: SetupLevelRef
  /** Stores the place's own level (null when it sets nothing). */
  saveSetup(next: PictureSetup | null): Promise<void>
  /** Fields the place does not have (an edit place has no passes; Forge's rack holds its LoRAs). */
  hide?: readonly SetupFieldId[]
}

export function ImageInferenceDialog({ source, open, onOpenChange }: { source: ImageConfigSource; open: boolean; onOpenChange: (open: boolean) => void }) {
  return <Modal open={open} onOpenChange={onOpenChange} title={source.title} description={source.description} width="xl" height="44rem" bodyClassName="flex flex-col overflow-hidden">
    <SourceForm source={source} onClose={() => onOpenChange(false)} />
  </Modal>
}

/** The form once a workspace is open (the setups are the workspace's); its draft starts from the place's own level. */
function SourceForm({ source, onClose }: { source: ImageConfigSource; onClose: () => void }) {
  const session = useQuery(workspaceSessionQuery)
  if (!session.data?.active?.storeId) {
    return <div className="p-5">{session.isPending ? <LoadingLine what="the workspace" /> : <InfoLine className="p-0">Open a workspace to configure image generation.</InfoLine>}</div>
  }
  const value = source.levels.find((level) => level.ref.kind === source.here.kind && level.ref.id === source.here.id)?.set ?? null
  return <PictureSetupForm levels={source.levels} here={source.here} value={value} onSave={source.saveSetup} onClose={onClose} pinned={source.pinned} hide={source.hide} />
}
