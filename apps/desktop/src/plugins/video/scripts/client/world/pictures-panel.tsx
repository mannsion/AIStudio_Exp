import { Settings2 } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { useEngines } from '~/lib/catalog/context'
import type { Entity, PictureJob } from '../../contracts/types'
import { adultOf, bareOn, drawOn, editOn } from '../../domain/defaults'
import { entitySetups, JOB_LABEL, PICTURE_JOBS } from '../../domain/pictures'
import { SettingsDialog } from '../page/settings-dialog'
import { useScripts } from '../state/hooks'

/**
 * What an entry's pictures are made with, one line per job (the script's setup, or its own over it), and the way to its own setups
 * in Settings › Pictures (the shared picture-setup editor, scoped to this entry). Bare references show only for a character while the
 * workspace allows adult content.
 */
export function PicturesPanel({ entity }: { entity: Entity }) {
  const { session, view } = useScripts()
  const engines = useEngines().image
  const [open, setOpen] = useState(false)
  if (!session) return null
  const own = entitySetups(entity)
  const jobs: PictureJob[] = PICTURE_JOBS.filter((job) => job !== 'bare' || (entity.kind === 'character' && adultOf(session, view?.adultContent === true)))
  const line = (job: PictureJob) => {
    const choice = (job === 'draw' ? drawOn : job === 'edit' ? editOn : bareOn)(session, entity)
    const engine = engines.find((one) => one.id === choice.engine)?.label ?? choice.engine
    const model = choice.model ? choice.model.split('/').pop()?.replace(/\.safetensors$/, '') : null
    return `${engine}${model ? ` · ${model}` : ''}${choice.loras.length ? ` · ${choice.loras.length} LoRA${choice.loras.length === 1 ? '' : 's'}` : ''}`
  }
  return <div className="space-y-1.5">
    <div className="flex items-center justify-between gap-2">
      <span className="text-small font-medium">Pictures</span>
      <Button variant="ghost" size="sm" onClick={() => setOpen(true)}><Settings2 className="size-3.5" />{PICTURE_JOBS.some((job) => own[job]) ? 'Own setup…' : 'Setup…'}</Button>
    </div>
    <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 text-[11px] text-muted-foreground">
      {jobs.map((job) => <div key={job} className="contents">
        <dt>{JOB_LABEL[job]}</dt>
        <dd className="truncate" title={line(job)}>{line(job)}{own[job] ? <span className="ml-1 rounded-full bg-primary/12 px-1.5 text-[10px] font-medium text-primary">own</span> : null}</dd>
      </div>)}
    </dl>
    <SettingsDialog open={open} onOpenChange={setOpen} entity={entity.id} />
  </div>
}
