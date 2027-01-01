import { weightroomSourceCredentialId } from '../../../../../infrastructure/conductor/contracts/weightroom'
import { parseStartupSettings } from '../../lib/startup/config'
import { canonicalSettingsJson } from '../../lib/settings-engine/documents'
import type { SettingsDocument } from '../../lib/settings-engine/types'
import type { SetupIssue, SetupState } from '../../lib/setup/types'
import { settingsEngine } from '../settings-engine/service'
import { globalState, readGlobalStateValue } from '../global-store/state'
import { readSecretFile } from '../../lib/secrets-store'
import { connectionEvidence, parseServiceSettings, serviceCredentialId } from '../../lib/services/config'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

export type Receipt = { fingerprint: string; completedAt: string } | null
type Dependencies = {
  snapshot: () => Promise<SetupCapture>
  writeReceipt: (receipt: Exclude<Receipt, null>) => Promise<void>
}

export type SetupCapture = { documents: SettingsDocument[]; credentials: Record<string, string>; receipt: Receipt }

/** Evidence is derived from one immutable capture, with no subsequent storage reads. */
export async function evaluateSetupState({ documents, credentials, receipt }: SetupCapture): Promise<SetupState> {
  const startup = parseStartupSettings(documents.find((item) => item.id === 'app/startup')?.value)
  const runtime = parseServiceSettings(documents.find((item) => item.id === 'app/services')?.value)
  const { connections } = runtime
  const issues: SetupIssue[] = []
  // A required service the catalog lets be turned off (the vision service) is required only while it is not disabled.
  const turnedOff = (id: string) => connections[id]?.mode === 'disabled' && (bootstrap.services.find((entry) => entry.id === id)?.allowedModes as readonly string[] | undefined)?.includes('disabled') === true
  const services = new Set([startup.libraryService, ...startup.requiredServices.filter((id) => !turnedOff(id))])
  const issue = (id: string, label: string, message: string) => issues.push({ id, label, message, href: '/' })
  const library = connections[startup.libraryService]
  if (!library?.configuration.home.trim()) issue('library:home', 'Model library', 'Choose and verify the Weightroom library location first.')
  for (const source of startup.libraryCredentials) if (!credentials[weightroomSourceCredentialId(startup.libraryService, source)]) issue(`library:credential:${source}`, source === 'hf' ? 'Hugging Face' : 'Civitai', 'Save the required model-source token in the global store.')
  for (const id of services) {
    const service = bootstrap.services.find((entry) => entry.id === id)
    const connection = connections[id]
    if (!service || !connection || connection.mode === 'disabled') issue(`service:${id}`, service?.label ?? id, 'Enable this required runtime service.')
    else if (connection.mode === 'local' && service.hardware) {
      if (!connection.computeBackend) issue(`backend:${id}`, service.label, 'Choose an available compute backend in setup.')
      if (!connection.device) issue(`device:${id}`, service.label, 'Choose its compute device in setup.')
    }
  }
  const payload = canonicalSettingsJson({ startup, connections: Object.fromEntries([...services].sort().map((id) => [id, connectionEvidence(id, connections[id])])), libraryCredentials: Object.fromEntries(startup.libraryCredentials.map((source) => [source, credentials[weightroomSourceCredentialId(startup.libraryService, source)] ?? null])), serviceCredentials: Object.fromEntries([...services].sort().filter((id) => connections[id]?.mode === 'remote').map((id) => [id, credentials[serviceCredentialId(id)] ?? null])), services: [...services].sort() })
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(payload))
  const fingerprint = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('')
  return { required: startup.required, complete: !startup.required || (!issues.length && receipt?.fingerprint === fingerprint), issues, fingerprint, requiredServices: [...services] }
}

/** Setup is a validation of current configuration, never an unconditional persisted bypass flag. */
export function createSetupService(deps: Dependencies) {
  const state = async () => evaluateSetupState(await deps.snapshot())
  return {
    state,
    async complete(fingerprint: string) {
      const current = await state()
      if (current.issues.length) throw new Error('Complete the required configuration before continuing.')
      if (current.fingerprint !== fingerprint) throw new Error('Setup configuration changed. Review the current requirements before continuing.')
      await deps.writeReceipt({ fingerprint, completedAt: new Date().toISOString() })
      return state()
    },
  }
}

export function createSetupSnapshotReader(engine: Pick<typeof settingsEngine, 'readGlobalWithFiles'>) {
  return () => engine.readGlobalWithFiles(async (documents, files): Promise<SetupCapture> => ({
    documents, credentials: (await readSecretFile(files)).secrets,
    receipt: await readGlobalStateValue<Receipt>(files, 'setup', null),
  }))
}

export const readSetupSnapshot = createSetupSnapshotReader(settingsEngine)
const setup = createSetupService({ snapshot: readSetupSnapshot, writeReceipt: (receipt) => globalState.write('setup', receipt) })
export const readSetupState = setup.state
export const finishSetup = setup.complete
