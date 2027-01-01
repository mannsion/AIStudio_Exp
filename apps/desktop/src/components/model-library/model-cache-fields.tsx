import type { WeightroomSetupStatus } from '../../../../../infrastructure/conductor/contracts/runtime-setup'
import { CredentialInput, type CredentialInputProps } from '~/components/credentials/credential-input'
import { FormField } from '~/components/forms/field'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { libraryCredentialLabels, missingLibraryCredentials } from '~/lib/setup/runtime-draft'

/** The backend resolves native defaults; this form only edits the explicit location and credential drafts. */
export function ModelCacheFields({ status, home, onHomeChange, hf, civitai, disabled = false }: {
  status: WeightroomSetupStatus
  home: string
  onHomeChange: (home: string) => void
  hf: Omit<CredentialInputProps, 'id' | 'label' | 'stored'>
  civitai: Omit<CredentialInputProps, 'id' | 'label' | 'stored'>
  disabled?: boolean
}) {
  const missing = missingLibraryCredentials(status, { hf: { value: hf.value, clear: hf.cleared }, civitai: { value: civitai.value, clear: civitai.cleared } })
  return <div className="space-y-6">
    <FormField label="Model library location" htmlFor="weightroom-home" hint="Choose a disk with enough space for the models you want to keep.">
      <Input id="weightroom-home" aria-label="Model library location" className="h-11 font-mono text-base" value={home} disabled={disabled} onChange={(event) => onHomeChange(event.target.value)} />
      <div className="flex flex-wrap items-start gap-2"><Button className="h-11 text-base" variant="outline" disabled={disabled || home === status.defaultHome} onClick={() => onHomeChange(status.defaultHome)}>{status.defaultSource === 'configured' ? 'Use existing location' : 'Use cache default'}</Button><p className="min-w-0 flex-1 break-all text-sm leading-relaxed text-muted-foreground">{status.defaultHome}</p></div>
    </FormField>
    <div className="grid gap-6 lg:grid-cols-2">
      <FormField label={`Hugging Face token · ${status.requiredCredentials.includes('hf') ? 'required' : 'optional'}`} htmlFor="weightroom-hf-token" hint="Used for model search and downloads from Hugging Face."><CredentialInput {...hf} id="weightroom-hf-token" label="Hugging Face token" stored={status.credentials.hf} required={status.requiredCredentials.includes('hf')} disabled={disabled || hf.disabled} /></FormField>
      <FormField label={`Civitai API key · ${status.requiredCredentials.includes('civitai') ? 'required' : 'optional'}`} htmlFor="weightroom-civitai-key" hint="Used for model search and downloads from Civitai."><CredentialInput {...civitai} id="weightroom-civitai-key" label="Civitai API key" stored={status.credentials.civitai} required={status.requiredCredentials.includes('civitai')} disabled={disabled || civitai.disabled} /></FormField>
    </div>
    {missing.length ? <p role="status" className="text-base leading-relaxed">Add {missing.map((id) => libraryCredentialLabels[id]).join(' and ')} before starting the model library.</p> : null}
  </div>
}
