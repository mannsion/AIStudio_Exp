import { Button } from '~/components/ui/button'
import { SecretInput } from '~/components/ui/secret-input'

/** Controlled credential draft shared by setup and settings. Saved secret values never enter this component. */
export type CredentialInputProps = {
  id: string
  label: string
  value: string
  stored: boolean
  preview?: string
  cleared: boolean
  disabled?: boolean
  required?: boolean
  placeholder?: string
  onChange: (value: string) => void
  onClearedChange: (cleared: boolean) => void
}

export function CredentialInput({ id, label, value, stored, preview, cleared, disabled = false, required = false, placeholder, onChange, onClearedChange }: CredentialInputProps) {
  const replacing = value.trim().length > 0
  return <div className="space-y-2">
    <div className="flex items-center gap-2">
      <SecretInput id={id} aria-label={label} aria-required={required} className="h-11 text-base disabled:opacity-100" value={value} disabled={disabled || cleared} placeholder={stored ? preview ?? 'Saved — leave blank to keep it' : placeholder} onChange={(event) => { onClearedChange(false); onChange(event.target.value) }} />
      {stored && !replacing ? <Button className="h-11 text-base" variant="outline" disabled={disabled} onClick={() => onClearedChange(!cleared)}>{cleared ? 'Keep' : 'Remove'}</Button> : null}
    </div>
    <p className="text-sm leading-relaxed text-muted-foreground">{cleared ? 'Removed when you save.' : replacing ? 'New value ready to save.' : stored ? 'A credential is saved.' : 'No credential saved.'} Credentials stay in this machine's private secrets file (never in settings or exports).</p>
  </div>
}
