import { useQueryClient } from '@tanstack/react-query'
import { Plus } from 'lucide-react'
import { type FormEvent, type ReactNode, useId, useMemo, useState } from 'react'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Modal, ModalForm } from '~/components/ui/modal'
import { Select } from '~/components/ui/select'
import { Textarea } from '~/components/ui/textarea'
import { childFolders } from '~/plugins/image-edit/make/domain/scopes'
import type { ImageLibrary } from '~/plugins/image-edit/make/contracts/types'
import { useAction } from '~/lib/hooks/use-action'
import { useEngines } from '~/lib/catalog/context'
import { usePolicies } from '~/lib/policies/context'
import { usePluginHost, usePluginRemembered } from '~/lib/plugins/host/context'
import { createImageSession } from '~/plugins/image-edit/make/client/api'
import { refreshLibrary, useImageLibrary } from '~/plugins/image-edit/make/client/library/hooks'
import { scopeHref } from '~/plugins/image-edit/make/client/library/tree'

/** Every folder, nested names: "Elves › Rangers". */
function folderChoices(library: ImageLibrary): { id: string; label: string }[] {
  const choices: { id: string; label: string }[] = []
  const walk = (parent: string | null, names: string[]) => {
    for (const folder of childFolders(library, parent)) {
      const path = [...names, folder.name]
      choices.push({ id: folder.id, label: path.join(' › ') })
      walk(folder.id, path)
    }
  }
  walk(null, [])
  return choices
}

/**
 * Creates an image session: name, what it starts with (optional), engine and folder. Started from a folder, it is preselected;
 * the engine last chosen is remembered ('' follows the workspace default). Creating one opens it. Its state lives here, so callers mount it only while it is open.
 */
export function NewSessionDialog({ open, onOpenChange, folder }: { open: boolean; onOpenChange: (open: boolean) => void; folder?: string | null }) {
  const policies = usePolicies()
  const host = usePluginHost()
  const queryClient = useQueryClient()
  const engines = useEngines().image
  const library = useImageLibrary()
  const [remembered, rememberEngine] = usePluginRemembered('images.new-session.engine')
  const { run, busy, error } = useAction()
  const [chosen, setChosen] = useState(remembered)
  const [folderId, setFolderId] = useState(folder ?? '')
  const [name, setName] = useState('')
  const [concept, setConcept] = useState('')
  const ids = { name: useId(), concept: useId(), engine: useId(), folder: useId() }
  // An engine that is not (or no longer) registered falls back to the workspace default.
  const engineId = engines.some((item) => item.id === chosen) ? chosen : ''
  const folders = useMemo(() => library.data ? folderChoices(library.data) : [], [library.data])
  const folderValue = folders.some((item) => item.id === folderId) ? folderId : ''

  function pick(next: string) {
    setChosen(next)
    rememberEngine(next)
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void run(async () => {
      const session = await createImageSession({ data: { name: name.trim(), engine: engineId || null, folder: folderValue || null, ...(concept.trim() ? { concept: concept.trim() } : {}) } })
      refreshLibrary(queryClient)
      await host.navigation.open(scopeHref({ kind: 'session', id: session.id }))
      onOpenChange(false)
    })
  }

  // what it starts with is optional and only a starting point: each request in the session decides what it makes
  return <Modal open={open} onOpenChange={onOpenChange} title="New image session" description="Any engine, changeable at any time: the agent switches engines, models and LoRAs when you ask.">
    <ModalForm onSubmit={submit} onCancel={() => onOpenChange(false)} submitLabel="Create session" busy={busy} disabled={!name.trim()} error={error}>
      <FormField size="sm" label="Name" htmlFor={ids.name}>
        <Input id={ids.name} autoFocus value={name} maxLength={policies.validation.nameChars} onChange={(event) => setName(event.target.value)} placeholder="e.g. Elf concepts" />
      </FormField>
      <FormField size="sm" label="Starts with" htmlFor={ids.concept}>
        <Textarea id={ids.concept} rows={3} value={concept} maxLength={policies.validation.descriptionChars} onChange={(event) => setConcept(event.target.value)} placeholder="Optional: an idea to start from, e.g. elf ranger character concepts, painterly. Later requests can ask for anything." />
      </FormField>
      <FormField size="sm" label="Engine" htmlFor={ids.engine}>
        <Select id={ids.engine} value={engineId} disabled={busy} onChange={(event) => pick(event.target.value)}>
          <option value="">Workspace default</option>
          {engines.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
        </Select>
      </FormField>
      <FormField size="sm" label="Folder" htmlFor={ids.folder}>
        <Select id={ids.folder} value={folderValue} disabled={busy} onChange={(event) => setFolderId(event.target.value)}>
          <option value="">Root</option>
          {folders.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
        </Select>
      </FormField>
    </ModalForm>
  </Modal>
}

/** A button that opens the new-session dialog (`children` replace its label; `size` xs for compact rows). */
export function NewSessionButton({ folder, children, size = 'sm' }: { folder?: string | null; children?: ReactNode; size?: 'sm' | 'xs' }) {
  const [open, setOpen] = useState(false)
  return <>
    <Button size={size} onClick={() => setOpen(true)}>{children ?? <><Plus className={size === 'xs' ? 'size-3' : 'size-3.5'} />New session</>}</Button>
    {open ? <NewSessionDialog open onOpenChange={setOpen} folder={folder} /> : null}
  </>
}
