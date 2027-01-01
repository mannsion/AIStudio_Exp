import { useQuery } from '@tanstack/react-query'
import { SettingsRow } from '~/components/settings/settings-layout'
import { useSettingsForm } from '~/components/settings/settings-form'
import { CredentialInput } from '~/components/credentials/credential-input'
import { secretStatusQuery } from '~/lib/secrets'

export function SecretField({
  id,
  label,
  description,
  placeholder,
}: {
  id: string
  label: string
  description?: string
  placeholder?: string
}) {
  const { secretDrafts, setSecretDraft, clearedSecrets, setSecretCleared } =
    useSettingsForm()
  const { data } = useQuery(secretStatusQuery([id]))
  const status = data?.[id]
  const value = secretDrafts[id] ?? ''
  const cleared = Boolean(clearedSecrets[id])

  return (
    <SettingsRow label={label} htmlFor={id} description={description}>
      <CredentialInput id={id} label={label} value={value} stored={Boolean(status?.set)} preview={status?.preview} cleared={cleared} placeholder={placeholder} onChange={(next) => setSecretDraft(id, next)} onClearedChange={(next) => setSecretCleared(id, next)} />
    </SettingsRow>
  )
}
