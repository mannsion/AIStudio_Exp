import { timingSafeEqual } from 'node:crypto'
import * as v from 'valibot'
import type { ConfigureServiceRequest, SetupConfigurationRepository, SetupRepositorySnapshot } from '../../../../../infrastructure/conductor/contracts/setup'
import { parseServiceSettings, serviceConnectionSchema, serviceCredentialId } from '../../lib/services/config'
import { prepareSecretChange, prepareSecretChanges } from '../../lib/secrets-store'
import { desktopBootstrap } from '../../lib/policies/bootstrap'
import { settingsEngine } from '../settings-engine/service'
import { conductorServiceConfig } from '../services/local-service'
import { configureWeightroomSchema, configureServicesSchema } from '../../lib/setup/runtime-validation'
import { parseStartupSettings } from '../../lib/startup/config'
import { weightroomSourceCredentialId } from '../../../../../infrastructure/conductor/contracts/weightroom'
import { createSetupSnapshotReader, evaluateSetupState, finishSetup, readSetupSnapshot } from './service'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }

/** GPU services that may be turned off (the video engine): set up beside the required ones, never required to boot. */
const optionalGpuServices = bootstrap.services.filter((service) => service.hardware && (service.allowedModes as readonly string[]).includes('disabled')).map((service) => service.id)

const configureSchema = v.strictObject({
  service: v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/)), connection: serviceConnectionSchema,
  revision: v.pipe(v.string(), v.maxLength(desktopBootstrap.settings.documentBytes)),
  credential: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(desktopBootstrap.secrets.valueChars)))),
})

export function createSetupRepository(deps: { engine: Pick<typeof settingsEngine, 'readGlobalWithFiles' | 'updateGlobalWithFiles' | 'updateGlobalDocumentsWithFiles'>; finish: (fingerprint: string) => Promise<unknown> }): SetupConfigurationRepository {
const readSnapshot = createSetupSnapshotReader(deps.engine)
const repository: SetupConfigurationRepository = {
  async snapshot(): Promise<SetupRepositorySnapshot> {
    const captured = await readSnapshot()
    const document = captured.documents.find((document) => document.id === 'app/services')!
    const { connections } = parseServiceSettings(document.value)
    const startup = parseStartupSettings(captured.documents.find((document) => document.id === 'app/startup')!.value)
    return {
      evidence: await evaluateSetupState(captured), revision: document.source, connections,
      runtime: { libraryService: startup.libraryService, requiredCredentials: startup.libraryCredentials },
      sourceCredentials: { hf: captured.credentials[weightroomSourceCredentialId(startup.libraryService, 'hf')] ?? null, civitai: captured.credentials[weightroomSourceCredentialId(startup.libraryService, 'civitai')] ?? null },
      credentials: Object.fromEntries(Object.keys(connections).map((id) => [id, captured.credentials[serviceCredentialId(id)] ?? null])),
    }
  },
  async configure(input: ConfigureServiceRequest): Promise<SetupRepositorySnapshot> {
    const request = v.parse(configureSchema, input)
    if (request.connection.mode !== 'remote' && request.credential) throw new Error('Only remote connections accept a service API credential.')
    await deps.engine.updateGlobalWithFiles('app/services', request.revision, (value) => {
      const current = parseServiceSettings(value)
      return parseServiceSettings({ ...current, connections: { ...current.connections, [request.service]: request.connection } })
    }, async (files) => request.credential === undefined ? [] : [await prepareSecretChange(files, serviceCredentialId(request.service), request.credential)])
    return repository.snapshot()
  },
  async complete(fingerprint: string): Promise<SetupRepositorySnapshot> {
    const captured = await repository.snapshot()
    if (captured.evidence.fingerprint !== fingerprint) throw new Error('Runtime configuration changed. Verify the current settings again.')
    await deps.finish(fingerprint)
    return repository.snapshot()
  },
  async configureWeightroom(input) {
    const request = v.parse(configureWeightroomSchema, input)
    const capture = await readSnapshot()
    const startup = parseStartupSettings(capture.documents.find((document) => document.id === 'app/startup')!.value)
    await deps.engine.updateGlobalDocumentsWithFiles([{ id: 'app/startup', expectedSource: capture.documents.find((document) => document.id === 'app/startup')!.source, mutate: (value) => value }, { id: 'app/services', expectedSource: request.revision, mutate: (value) => {
      const current = parseServiceSettings(value)
      const connection = current.connections[startup.libraryService]
      return parseServiceSettings({ ...current, connections: { ...current.connections, [startup.libraryService]: { ...connection, configuration: { ...connection.configuration, home: request.home } } } })
    } }], async (files) => [await prepareSecretChanges(files, Object.fromEntries(Object.entries(request.credentials ?? {}).map(([source, value]) => [weightroomSourceCredentialId(startup.libraryService, source as 'hf' | 'civitai'), value!])))])
    return repository.snapshot()
  },
  async configureServices(input) {
    const request = v.parse(configureServicesSchema, input)
    const capture = await readSnapshot()
    const startup = parseStartupSettings(capture.documents.find((document) => document.id === 'app/startup')!.value)
    const allowed = new Set([...startup.requiredServices.filter((id) => id !== startup.libraryService), ...optionalGpuServices])
    if (Object.keys(request.connections).some((id) => !allowed.has(id))) throw new Error('This service cannot be changed through service setup.')
    const keys: Record<string, string | null> = {}
    for (const [id, value] of Object.entries(request.credentials ?? {})) {
      if (!request.connections[id] || (value && request.connections[id].mode !== 'remote')) throw new Error('Service credentials must name a changed remote connection.')
      keys[serviceCredentialId(id)] = value
    }
    await deps.engine.updateGlobalDocumentsWithFiles([
      { id: 'app/startup', expectedSource: capture.documents.find((document) => document.id === 'app/startup')!.source, mutate: (value) => value },
      { id: 'app/services', expectedSource: request.revision, mutate: (value: unknown) => {
        const current = parseServiceSettings(value)
        return parseServiceSettings({ ...current, connections: { ...current.connections, ...request.connections } })
      } },
    ], async (files) => [await prepareSecretChanges(files, keys)])
    return repository.snapshot()
  },
}
return repository
}

export const setupRepository = createSetupRepository({ engine: settingsEngine, finish: finishSetup })

async function readBody(request: Request) {
  if (!request.body) throw new Error('A setup request body is required.')
  const reader = request.body.getReader()
  const chunks: Uint8Array[] = []
  let size = 0
  try {
    for (;;) {
      const chunk = await reader.read()
      if (chunk.done) break
      size += chunk.value.byteLength
      if (size > desktopBootstrap.settings.documentBytes + desktopBootstrap.secrets.bytes) { await reader.cancel(); throw new Error('The setup request exceeds its size limit.') }
      chunks.push(chunk.value)
    }
  } finally { reader.releaseLock() }
  const bytes = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength }
  try { return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)) as unknown } catch { throw new Error('Invalid setup request JSON.') }
}

/** Private configuration repository for Conductor; never accepts browser cookies as authority. */
export async function setupRepositoryResponse(request: Request, repository = setupRepository, token = conductorServiceConfig().token): Promise<Response> {
  const expected = Buffer.from(token)
  const actual = Buffer.from(request.headers.get('authorization')?.replace(/^Bearer /, '') ?? '')
  const headers = { 'cache-control': 'no-store', 'content-type': 'application/json', 'x-content-type-options': 'nosniff' }
  if (!expected.length || expected.length !== actual.length || !timingSafeEqual(expected, actual)) return new Response('{"error":"Unauthorized configuration repository request."}', { status: 401, headers })
  try {
    if (request.method === 'GET') return Response.json(await repository.snapshot(), { headers })
    const body = await readBody(request)
    const input = v.parse(v.variant('action', [
      v.strictObject({ action: v.literal('configure'), request: configureSchema }),
      v.strictObject({ action: v.literal('complete'), fingerprint: v.pipe(v.string(), v.regex(/^[0-9a-f]{64}$/)) }),
      v.strictObject({ action: v.literal('weightroom'), request: configureWeightroomSchema }),
      v.strictObject({ action: v.literal('services'), request: configureServicesSchema }),
    ]), body)
    const result = input.action === 'configure' ? await repository.configure(input.request) : input.action === 'weightroom' ? await repository.configureWeightroom(input.request) : input.action === 'services' ? await repository.configureServices(input.request) : await repository.complete(input.fingerprint)
    return Response.json(result, { headers })
  } catch (error) {
    // Validator diagnostics may include credential input. Return only errors from domain operations.
    const message = error instanceof v.ValiError ? 'Invalid setup configuration request.' : error instanceof Error ? error.message : 'Setup configuration could not be saved.'
    return Response.json({ error: message }, { status: 409, headers })
  }
}

