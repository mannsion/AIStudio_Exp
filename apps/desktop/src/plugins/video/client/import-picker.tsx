import { imageImportCapability, type ImportPickerProps } from '~/lib/plugins/capabilities/image-import'
import { usePluginHost } from '~/lib/plugins/host/context'

/**
 * "Add from imports": the `image-import@1` picker (Image › Import is the only way pictures from outside come in). Mounts only
 * while open; with no provider it shows nothing. Shared by Studio and Scratch.
 */
export function ImportPicker(props: ImportPickerProps) {
  return props.open ? <Open {...props} /> : null
}

function Open(props: ImportPickerProps) {
  const host = usePluginHost()
  const imports = host.capabilities.get(imageImportCapability)
  return imports ? <imports.Picker {...props} /> : null
}
