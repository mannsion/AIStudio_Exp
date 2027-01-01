import { LoaderCircle } from 'lucide-react'
import { useState } from 'react'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'

/** Inline password field with an Open button: Enter submits, Esc cancels; a wrong password shows below and keeps the field. */
export function UnlockField({ onUnlock, onCancel }: { onUnlock: (password: string) => Promise<void>; onCancel: () => void }) {
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function submit() {
    if (!password || busy) return
    setBusy(true); setError(null)
    try { await onUnlock(password) } catch (cause) { setError(errorMessage(cause)); setBusy(false) }
  }
  return <div className="space-y-1.5 px-4 pb-3">
    <div className="flex items-center gap-2">
      <Input
        autoFocus
        type="password"
        autoComplete="current-password"
        aria-label="Workspace password"
        placeholder="Password"
        value={password}
        disabled={busy}
        onChange={(event) => setPassword(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter') { event.preventDefault(); void submit() }
          else if (event.key === 'Escape') { event.preventDefault(); onCancel() }
        }}
      />
      <Button size="sm" disabled={busy || !password} onClick={() => void submit()}>{busy ? <LoaderCircle className="size-3.5 animate-spin" /> : null}Open</Button>
    </div>
    <ErrorLine variant="inline" message={error} />
  </div>
}
