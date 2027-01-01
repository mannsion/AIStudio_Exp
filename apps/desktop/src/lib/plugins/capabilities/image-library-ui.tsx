import { Button } from '~/components/ui/button'
import { Modal } from '~/components/ui/modal'
import { capabilityProvider } from '~/plugins/registry/manifests'
import { usePluginHost, usePluginHostState } from '../host/context'
import { imageLibraryCapability, type ImageLibraryAttachmentsProps, type ImageLibraryPickerProps } from './image-library'
import { agentAttachmentKey } from '~/plugins/registry/attachments'

export function ImageLibraryPicker(props: ImageLibraryPickerProps) {
  const host = usePluginHost()
  usePluginHostState()
  const library = host.capabilities.get(imageLibraryCapability)
  if (library) return <library.Picker {...props} />
  const provider = capabilityProvider(imageLibraryCapability.id, imageLibraryCapability.version)
  return <Modal open={props.open} onOpenChange={props.onOpenChange} width="sm" title="Configure the image library"
    description={provider ? `${provider.label} provides the image picker. Complete its setup before using its library from another plugin.` : 'No installed plugin provides the image library.'}
    footer={<>
      <Button variant="outline" onClick={() => props.onOpenChange(false)}>Close</Button>
      {provider ? <Button onClick={() => { props.onOpenChange(false); void host.navigation.openPlugin(provider.id) }}>Open plugin setup</Button> : null}
    </>} />
}

export function ImageLibraryAttachments(props: ImageLibraryAttachmentsProps) {
  const host = usePluginHost()
  usePluginHostState()
  const library = host.capabilities.get(imageLibraryCapability)
  if (library) return <library.Attachments {...props} />
  return <ul className="flex flex-wrap gap-2" aria-label="Attached images">{props.items.map((item) => <li key={agentAttachmentKey(item)} className="rounded border border-border px-2 py-1 text-small text-muted-foreground">{item.label ?? 'Attached image'}{props.onRemove ? <button className="ml-2 underline" onClick={() => props.onRemove?.(agentAttachmentKey(item))}>Remove</button> : null}</li>)}</ul>
}
