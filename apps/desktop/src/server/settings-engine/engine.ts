import { canonicalSettingsJson, decodeSettingsDocument, encodeSettingsDocument, isPlainRecord, isSettingsId, isWorkspaceSettingsId, MAX_SETTINGS_DOCUMENT_BYTES, MAX_SETTINGS_DOCUMENTS, MAX_SETTINGS_TOTAL_BYTES } from '../../lib/settings-engine/documents'
import { acceptIncomingSettingsConflicts, effectiveMarkdown, mergeSettingsDocuments } from '../../lib/settings-engine/merge'
import type { SettingsConflict, SettingsDetail, SettingsDocument, SettingsEngine, SettingsScope, SettingsValue } from '../../lib/settings-engine/types'
import { cleanStorePath, createFiles, type FileChange, type FileStore, StorageLockedError } from '../storage/file-store'
import { desktopBootstrap } from '../../lib/policies/bootstrap'

export type GlobalSettingsMigration = { changes: { id: string; value: unknown; resolvedConflictPaths?: string[] }[]; retire: string[] }

export type SettingsEngineDependencies = {
  global: () => Promise<FileStore>
  defaults: () => Promise<Record<string, string>>
  workspace: () => FileStore | null
  onChange?: () => void
  /** Explicit application-owned schema upgrades, committed with ordinary source reconciliation. */
  migrateGlobal?: (current: readonly SettingsDocument[], incoming: readonly SettingsDocument[], previous: readonly SettingsDocument[]) => GlobalSettingsMigration | Promise<GlobalSettingsMigration>
  validate?: (document: SettingsDocument, documents: readonly SettingsDocument[]) => void | Promise<void>
  validateSet?: (documents: SettingsDocument[]) => void | Promise<void>
}

export type GlobalSettingsMutation = { id: string; expectedSource: string; mutate: (value: SettingsValue) => unknown }

type Baseline = { source: string; hash: string }
type Metadata = { format: 1; baseline: Baseline; conflicts: SettingsConflict[]; incoming?: Baseline | null }
type Broadcast = { format: 1; epoch: string; generation: number; documents: Record<string, number> }
type State = { documents: Map<string, SettingsDocument>; metadata: Map<string, Metadata>; broadcast: Broadcast }
type Change = { path: string; bytes: Uint8Array | null; type: string; maxBytes: number }
type BatchStore = FileStore & { revision?: () => Promise<number>; apply?: (changes: readonly Change[]) => Promise<void> }
const encoder = new TextEncoder()
const decoder = new TextDecoder('utf-8', { fatal: true })
const MAX_METADATA_BYTES = desktopBootstrap.settings.metadataBytes
const BROADCAST_FILE = 'settings-meta/broadcast.json'
const documentFile = (document: SettingsDocument) => `settings/${document.path}`
const metadataFile = (id: string) => `settings-meta/${id}.json`
const emptyBroadcast = (): Broadcast => ({ format: 1, epoch: '', generation: 0, documents: {} })
const emptyState = (): State => ({ documents: new Map(), metadata: new Map(), broadcast: emptyBroadcast() })
const clone = <T>(value: T): T => structuredClone(value)

function parseBroadcast(value: unknown): Broadcast {
  if (value === null) return emptyBroadcast()
  if (!isPlainRecord(value) || value.format !== 1 || !Number.isSafeInteger(value.generation) || (value.generation as number) < 0 || !isPlainRecord(value.documents)) throw new Error('Invalid settings broadcast metadata.')
  if (value.epoch !== undefined && (typeof value.epoch !== 'string' || !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value.epoch))) throw new Error('Invalid settings broadcast epoch.')
  for (const [id, generation] of Object.entries(value.documents)) {
    if (!isWorkspaceSettingsId(id) || !Number.isSafeInteger(generation) || (generation as number) < 1 || (generation as number) > (value.generation as number)) throw new Error('Invalid settings broadcast document.')
  }
  return { ...value, epoch: value.epoch ?? '' } as unknown as Broadcast
}

async function baseline(document: SettingsDocument): Promise<Baseline> {
  const digest = await crypto.subtle.digest('SHA-256', encoder.encode(document.source))
  return { source: document.source, hash: [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('') }
}

function effective(document: SettingsDocument, parent?: SettingsDocument): SettingsDocument {
  if (!parent || document.kind !== 'markdown') return document
  return decodeSettingsDocument(document.path, encodeSettingsDocument({ ...document, value: effectiveMarkdown(document.value as string, parent.value as string) }))
}

function assertScope(scope: SettingsScope, id?: string) {
  if (scope !== 'global' && scope !== 'workspace') throw new Error('Invalid settings scope.')
  if (id !== undefined && (!isSettingsId(id) || (scope === 'workspace' && !isWorkspaceSettingsId(id)))) throw new Error('This document is not configurable in the requested settings scope.')
}

function requireDocument(documents: Map<string, SettingsDocument>, id: string): SettingsDocument {
  const document = documents.get(id)
  if (!document) throw new Error(`Unknown settings document: ${id}`)
  return document
}

/** One engine owns source reconciliation; storage remains in each store's shared write queue. */
export function createSettingsEngine(deps: SettingsEngineDependencies): SettingsEngine & {
  /** Server-only read transaction. The callback may retry; never perform writes or nested engine calls in it. */
  readGlobalWithFiles<T>(read: (documents: SettingsDocument[], files: Pick<FileStore, 'read'>) => Promise<T>): Promise<T>
  updateGlobalDocumentsWithFiles(mutations: readonly GlobalSettingsMutation[], related: (files: Pick<FileStore, 'read'>) => Promise<FileChange[]>): Promise<SettingsDetail[]>
  updateGlobalWithFiles(id: string, expectedSource: string, mutate: (value: SettingsValue) => unknown, related: (files: Pick<FileStore, 'read'>) => Promise<FileChange[]>): Promise<SettingsDetail>
} {
  let defaults = new Map<string, SettingsDocument>()
  let initialized: Promise<void> | null = null
  const cache = new Map<string, { incarnation?: string; revision: number; state: State }>()

  function invalidate(storeKey?: string) {
    if (storeKey === undefined) cache.clear()
    else cache.delete(storeKey)
  }

  // Validation depends only on the documents' sources, so a set already validated is not checked again.
  const validated = new Set<string>()
  async function validate(documents: Map<string, SettingsDocument>) {
    const fingerprint = [...documents.values()].map((document) => `${document.id}\u0000${document.source}`).join('\u0001')
    if (validated.has(fingerprint)) return
    await validateUncached(documents)
    if (validated.size >= 16) validated.clear()
    validated.add(fingerprint)
  }

  async function validateUncached(documents: Map<string, SettingsDocument>) {
    let bytes = 0
    if (documents.size > MAX_SETTINGS_DOCUMENTS) throw new Error('Too many settings documents.')
    for (const document of documents.values()) {
      bytes += encoder.encode(document.source).byteLength
      if (bytes > MAX_SETTINGS_TOTAL_BYTES) throw new Error('Settings exceed the total size limit.')
      try { await deps.validate?.(clone(document), [...documents.values()].map(clone)) } catch (cause) {
        throw new Error(`Invalid settings document ${document.id}: ${cause instanceof Error ? cause.message : 'validation failed'}`, { cause })
      }
    }
    await deps.validateSet?.([...documents.values()].map(clone))
  }

  async function sourceDocuments() {
    const result = new Map<string, SettingsDocument>()
    for (const [path, source] of Object.entries(await deps.defaults()).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)) {
      const document = decodeSettingsDocument(path, source)
      if (result.has(document.id)) throw new Error('Duplicate default settings document id.')
      result.set(document.id, document)
    }
    if (!result.size) throw new Error('Default settings are empty.')
    await validate(result)
    return result
  }

  async function load(store: BatchStore): Promise<State> {
    for (let attempt = 0; attempt < desktopBootstrap.settings.readAttempts; attempt++) {
      let revision: number | undefined
      try { revision = await store.revision?.() } catch (error) { invalidate(store.key); throw error }
      const cached = cache.get(store.key)
      if (revision !== undefined && cached?.revision === revision && cached.incarnation === store.incarnation) return clone(cached.state)
      const state = emptyState()
      const files = createFiles(store)
      const listed = await files.list('settings')
      if (listed.length > MAX_SETTINGS_DOCUMENTS) throw new Error('Too many stored settings documents.')
      for (const file of listed) {
        if (!file.path.startsWith('settings/')) throw new Error('Invalid settings storage path.')
        const path = file.path.slice('settings/'.length)
        const bytes = await files.readBytes(file.path, MAX_SETTINGS_DOCUMENT_BYTES)
        if (!bytes) throw new Error('A settings document disappeared while reading.')
        let document: SettingsDocument
        try { document = decodeSettingsDocument(path, decoder.decode(bytes)) } catch (cause) {
          throw new Error(`Settings document ${path} is invalid. Restore its defaults or repair its source.`, { cause })
        }
        if (state.documents.has(document.id)) throw new Error('Duplicate stored settings document id.')
        state.documents.set(document.id, document)
        const meta: unknown = await files.readJson(metadataFile(document.id), MAX_METADATA_BYTES)
        if (!isPlainRecord(meta) || meta.format !== 1 || !isPlainRecord(meta.baseline) || typeof meta.baseline.source !== 'string' || typeof meta.baseline.hash !== 'string' || !Array.isArray(meta.conflicts)) throw new Error(`Settings baseline is missing or invalid: ${document.id}`)
        const before = decodeSettingsDocument(path, meta.baseline.source)
        if ((await baseline(before)).hash !== meta.baseline.hash) throw new Error('Settings baseline hash does not match its source.')
        for (const conflict of meta.conflicts) {
          if (!isPlainRecord(conflict) || typeof conflict.path !== 'string' || !['value', 'source-version'].includes(conflict.kind as string)) throw new Error('Invalid settings conflict metadata.')
          for (const name of ['baseline', 'current', 'incoming']) {
            const snapshot = conflict[name]
            if (!isPlainRecord(snapshot) || typeof snapshot.exists !== 'boolean' || (snapshot.exists && !Object.hasOwn(snapshot, 'value'))) throw new Error('Invalid settings conflict value.')
          }
        }
        if (meta.incoming !== undefined && meta.incoming !== null) {
          if (!isPlainRecord(meta.incoming) || typeof meta.incoming.source !== 'string' || typeof meta.incoming.hash !== 'string') throw new Error('Invalid incoming settings baseline.')
          const incoming = decodeSettingsDocument(path, meta.incoming.source)
          if ((await baseline(incoming)).hash !== meta.incoming.hash) throw new Error('Incoming settings hash does not match its source.')
        }
        state.metadata.set(document.id, meta as unknown as Metadata)
      }
      const broadcast: unknown = await files.readJson(BROADCAST_FILE, desktopBootstrap.settings.broadcastBytes)
      state.broadcast = parseBroadcast(broadcast)
      if (revision === undefined) return state
      const after = await store.revision!()
      if (after === revision) {
        cache.set(store.key, { incarnation: store.incarnation, revision, state: clone(state) })
        return state
      }
      invalidate(store.key)
    }
    throw new Error('Settings changed while reading. Try again.')
  }

  function stateChanges(before: State, after: State): Change[] {
    const changes: Change[] = []
    const json = (value: unknown) => `${canonicalSettingsJson(value)}\n`
    for (const id of new Set([...before.documents.keys(), ...after.documents.keys()])) {
      const previous = before.documents.get(id)
      const next = after.documents.get(id)
      if (previous?.source !== next?.source) changes.push({ path: documentFile(next ?? previous!), bytes: next ? encoder.encode(next.source) : null, type: next?.kind === 'markdown' ? 'text/markdown' : 'application/json', maxBytes: MAX_SETTINGS_DOCUMENT_BYTES })
      const previousMeta = before.metadata.get(id)
      const nextMeta = after.metadata.get(id)
      if ((previousMeta ? json(previousMeta) : null) !== (nextMeta ? json(nextMeta) : null)) changes.push({ path: metadataFile(id), bytes: nextMeta ? encoder.encode(json(nextMeta)) : null, type: 'application/json', maxBytes: MAX_METADATA_BYTES })
    }
    if (json(before.broadcast) !== json(after.broadcast)) changes.push({ path: BROADCAST_FILE, bytes: encoder.encode(json(after.broadcast)), type: 'application/json', maxBytes: desktopBootstrap.settings.broadcastBytes })
    return changes
  }

  async function applyChanges(store: BatchStore, changes: Change[]) {
    if (!changes.length) return
    invalidate(store.key)
    try {
      if (store.apply) await store.apply(changes)
      else {
        // Plain fixture stores lack transactions; the shared queue still orders their operations.
        const original = await Promise.all(changes.map((change) => store.read(change.path, change.maxBytes)))
        let written = 0
        try {
          for (const change of changes) {
            if (change.bytes === null) await store.remove(change.path)
            else await store.write(change.path, change.bytes, change.type, change.maxBytes)
            written++
          }
        } catch (error) {
          for (let index = written - 1; index >= 0; index--) {
            const change = changes[index]
            if (original[index] === null) await store.remove(change.path)
            else await store.write(change.path, original[index]!, change.type, change.maxBytes)
          }
          throw error
        }
      }
    } finally { invalidate(store.key) }
    deps.onChange?.()
  }

  async function commit(store: BatchStore, before: State, after: State) {
    await applyChanges(store, stateChanges(before, after))
  }

  async function rawSettingsPaths(store: FileStore): Promise<string[]> {
    const lists = await Promise.all([store.list('settings'), store.list('settings-meta')])
    return [...new Set(lists.flat().map((file) => {
      if (!file.path.startsWith('settings/') && !file.path.startsWith('settings-meta/')) throw new Error('Invalid settings storage path.')
      return file.path
    }))]
  }

  /** Omit only a deliberate repair target; every other document and baseline still has to parse. */
  async function loadWithout(store: FileStore, id: string): Promise<State> {
    const path = `settings/${id}.${id.startsWith('agents/') ? 'md' : 'json'}`
    return load({ ...store, revision: undefined, list: async (prefix) => (await store.list(prefix)).filter((file) => file.path !== path) })
  }

  async function recoveryBroadcast(store: FileStore): Promise<Broadcast> {
    const file = (await store.list('settings-meta')).find((entry) => entry.path === BROADCAST_FILE)
    if (!file || file.size > desktopBootstrap.settings.broadcastBytes) return emptyBroadcast()
    const bytes = await store.read(BROADCAST_FILE, desktopBootstrap.settings.broadcastBytes)
    try { return parseBroadcast(bytes ? JSON.parse(decoder.decode(bytes)) : null) } catch { return emptyBroadcast() }
  }

  /** Whole-store settings repair never reads unrelated private files or requires broken settings to parse. */
  async function replaceSettings(store: FileStore, next: State) {
    const changes = new Map<string, Change>((await rawSettingsPaths(store)).map((path) => [path, { path, bytes: null, type: 'application/json', maxBytes: MAX_METADATA_BYTES }]))
    for (const change of stateChanges(emptyState(), next)) changes.set(change.path, change)
    await applyChanges(store, [...changes.values()])
  }

  /** Returns the merged documents, each with the source it was merged from, for settleUpgrades. */
  async function reconcile(state: State, parents: Map<string, SettingsDocument>, sourceVersions: boolean): Promise<Map<string, string>> {
    const merges = new Map<string, string>()
    for (const [id, current] of state.documents) {
      const incoming = parents.get(id)
      const meta = state.metadata.get(id)!
      if (!incoming) {
        // Source trees have no version for a deleted file. Require an explicit retirement decision.
        if (meta.incoming !== null) state.metadata.set(id, {
          format: 1, baseline: meta.baseline, incoming: null,
          conflicts: [{ path: '', kind: 'source-version', baseline: { exists: true, value: meta.baseline.source }, current: { exists: true, value: current.source }, incoming: { exists: false } }],
        })
        continue
      }
      const nextBaseline = await baseline(incoming)
      if (meta.baseline.hash === nextBaseline.hash) {
        if (meta.incoming === null) state.metadata.set(id, { format: 1, baseline: nextBaseline, conflicts: [] })
        continue
      }
      const previous = decodeSettingsDocument(current.path, meta.baseline.source)
      if (sourceVersions && incoming.version <= previous.version) {
        state.metadata.set(id, {
          format: 1, baseline: nextBaseline, incoming: nextBaseline,
          conflicts: [{ path: '', kind: 'source-version', baseline: { exists: true, value: previous.source }, current: { exists: true, value: current.source }, incoming: { exists: true, value: incoming.source } }],
        })
        continue
      }
      const merged = mergeSettingsDocuments(previous, effective(current, previous), incoming)
      const oldConflicts = meta.incoming === null ? [] : meta.conflicts.filter((conflict) => !merged.conflicts.some((next) => next.path === conflict.path))
      const conflicts = [...oldConflicts, ...merged.conflicts]
      state.documents.set(id, effective(merged.document, incoming))
      state.metadata.set(id, { format: 1, baseline: nextBaseline, conflicts, ...(conflicts.length ? { incoming: nextBaseline } : {}) })
      merges.set(id, current.source)
    }
    return merges
  }

  /**
   * An upgrade never leaves a document its new contract rejects, so one stale customization cannot keep settings from loading.
   * A kept customization of a section or field the new default removed goes first; if the document still fails, the incoming
   * default replaces it and the replaced source stays in a source-version conflict for review.
   */
  async function settleUpgrades(state: State, parents: Map<string, SettingsDocument>, merges: Map<string, string>, documents: () => Map<string, SettingsDocument>) {
    if (!deps.validate) return
    const rejected = async (id: string) => {
      const all = documents()
      try { await deps.validate!(clone(all.get(id)!), [...all.values()].map(clone)); return false } catch { return true }
    }
    for (const [id, source] of merges) {
      const incoming = parents.get(id)
      if (!incoming || !state.documents.has(id) || !await rejected(id)) continue
      const meta = state.metadata.get(id)!
      const removed = meta.conflicts.filter((conflict) => conflict.kind === 'value' && conflict.path && !conflict.incoming.exists)
      if (removed.length) {
        const conflicts = meta.conflicts.filter((conflict) => !removed.includes(conflict))
        state.documents.set(id, effective(acceptIncomingSettingsConflicts(state.documents.get(id)!, incoming, removed), incoming))
        state.metadata.set(id, { format: 1, baseline: meta.baseline, conflicts, ...(conflicts.length ? { incoming: meta.baseline } : {}) })
        if (!await rejected(id)) continue
      }
      state.documents.set(id, clone(incoming))
      state.metadata.set(id, {
        format: 1, baseline: meta.baseline, incoming: meta.baseline,
        conflicts: [{ path: '', kind: 'source-version', baseline: { exists: true, value: incoming.source }, current: { exists: true, value: source }, incoming: { exists: true, value: incoming.source } }],
      })
    }
  }

  async function synchronizeGlobal() {
    const incoming = await sourceDocuments()
    const store = await deps.global()
    await createFiles(store).serial(async () => {
      const before = await load(store)
      const after = clone(before)
      if (!after.broadcast.epoch) after.broadcast.epoch = crypto.randomUUID()
      for (const [id, document] of incoming) {
        if (!after.documents.has(id)) {
          after.documents.set(id, document)
          after.metadata.set(id, { format: 1, baseline: await baseline(document), conflicts: [] })
        }
      }
      const merges = await reconcile(after, incoming, true)
      const migration = await deps.migrateGlobal?.([...after.documents.values()].map(clone), [...incoming.values()].map(clone), [...before.documents.values()].map(clone))
      if (migration) {
        const ids = [...migration.changes.map((change) => change.id), ...migration.retire]
        if (new Set(ids).size !== ids.length) throw new Error('A settings migration must target distinct documents.')
        for (const id of migration.retire) {
          if (incoming.has(id)) throw new Error('A settings migration cannot retire an active source document.')
          after.documents.delete(id)
          after.metadata.delete(id)
        }
        for (const change of migration.changes) {
          const current = after.documents.get(change.id)
          if (!current || !incoming.has(change.id)) throw new Error('A settings migration must update an active source document.')
          after.documents.set(change.id, decodeSettingsDocument(current.path, encodeSettingsDocument({ ...current, value: change.value })))
          const meta = after.metadata.get(change.id)!
          const conflicts = meta.conflicts.filter((conflict) => !(change.resolvedConflictPaths ?? []).some((path) => conflict.path === path || conflict.path.startsWith(`${path}/`)))
          const updated = { ...meta, conflicts }
          if (!conflicts.length) delete updated.incoming
          after.metadata.set(change.id, updated)
        }
      }
      await settleUpgrades(after, incoming, merges, () => after.documents)
      await validate(after.documents)
      await commit(store, before, after)
      defaults = incoming
    })
  }

  function initialize(): Promise<void> {
    if (!initialized) {
      const pending = synchronizeGlobal().catch((error) => { if (initialized === pending) initialized = null; throw error })
      initialized = pending
    }
    return initialized
  }

  function effectiveDocuments(global: State, workspace?: State) {
    const documents = clone(global.documents)
    if (workspace) for (const [id, document] of workspace.documents) {
      if (!isWorkspaceSettingsId(id)) throw new Error('A workspace contains a document outside its settings scope.')
      const parent = global.documents.get(id)
      documents.set(id, effective(document, parent))
    }
    return documents
  }

  async function reconciledWorkspace(global: State, before: State) {
    const after = clone(before)
    const epochChanged = after.broadcast.epoch !== global.broadcast.epoch
    const consumedGeneration = epochChanged ? 0 : after.broadcast.generation
    if (epochChanged || consumedGeneration < global.broadcast.generation) {
      for (const [id, generation] of Object.entries(global.broadcast.documents)) if (generation > consumedGeneration) {
        after.documents.delete(id)
        after.metadata.delete(id)
      }
      if (global.broadcast.generation > 0 || after.broadcast.generation > 0 || after.broadcast.epoch) {
        after.broadcast = { format: 1, epoch: global.broadcast.epoch, generation: global.broadcast.generation, documents: {} }
      }
    }
    for (const id of after.documents.keys()) assertScope('workspace', id)
    await settleUpgrades(after, global.documents, await reconcile(after, global.documents, false), () => effectiveDocuments(global, after))
    await validate(effectiveDocuments(global, after))
    return after
  }

  async function prepareWorkspace(global: State, store: FileStore) {
    const before = await load(store)
    const after = await reconciledWorkspace(global, before)
    await commit(store, before, after)
    return after
  }

  async function within<T>(scope: SettingsScope, workspace: FileStore | null, operation: (globalStore: FileStore, global: State, workspaceStore?: FileStore, workspaceState?: State) => Promise<T>): Promise<T> {
    assertScope(scope)
    if (scope === 'workspace' && !workspace) throw new StorageLockedError('Open a workspace to use workspace settings.')
    await initialize()
    const globalStore = await deps.global()
    return createFiles(globalStore).serial(async () => {
      const global = await load(globalStore)
      await validate(global.documents)
      if (scope === 'global') return operation(globalStore, global)
      if (globalStore.key === workspace!.key) throw new Error('Global settings and workspace settings must use different stores.')
      return createFiles(workspace!).serial(async () => operation(globalStore, global, workspace!, await prepareWorkspace(global, workspace!)))
    })
  }

  function detail(scope: SettingsScope, id: string, global: State, workspace?: State): SettingsDetail {
    assertScope(scope, id)
    const parent = scope === 'global' ? defaults.get(id) : global.documents.get(id)
    const state = scope === 'global' ? global : workspace!
    const own = state.documents.get(id)
    const document = own ? (scope === 'workspace' ? effective(own, parent) : own) : parent
    if (!document) throw new Error(`Unknown settings document: ${id}`)
    return clone({ ...document, scope, inherited: scope === 'workspace' ? !own : document.source === parent?.source, defaultSource: parent?.source ?? '', conflicts: state.metadata.get(id)?.conflicts ?? [] })
  }

  function listDetails(scope: SettingsScope, global: State, workspace?: State) {
    const ids = new Set([...global.documents.keys(), ...(workspace?.documents.keys() ?? [])])
    return [...ids].filter((id) => scope === 'global' || isWorkspaceSettingsId(id)).sort().map((id) => detail(scope, id, global, workspace))
  }

  async function savedState(scope: SettingsScope, id: string, source: string, global: State, workspace?: State, validateCandidate = true): Promise<State> {
    assertScope(scope, id)
    const existing = detail(scope, id, global, workspace)
    let candidate = decodeSettingsDocument(existing.path, source)
    if (candidate.version !== existing.version) throw new Error('Edit settings values without changing their source version.')
    const parent = scope === 'global' ? defaults.get(id) : global.documents.get(id)
    candidate = effective(candidate, parent)
    const next = clone(scope === 'global' ? global : workspace!)
    next.documents.set(id, candidate)
    next.metadata.set(id, parent ? { format: 1, baseline: await baseline(parent), conflicts: [] } : { format: 1, baseline: next.metadata.get(id)!.baseline, conflicts: [], incoming: null })
    if (validateCandidate) await validate(scope === 'global' ? next.documents : effectiveDocuments(global, next))
    return next
  }

  function selectedIds(global: State, ids?: string[]) {
    const selected = ids ?? [...global.documents.keys()].filter(isWorkspaceSettingsId)
    if (new Set(selected).size !== selected.length) throw new Error('Settings document selections cannot contain duplicates.')
    for (const id of selected) { assertScope('workspace', id); requireDocument(global.documents, id) }
    return selected
  }

  async function updateGlobalDocumentsWithFiles(mutations: readonly GlobalSettingsMutation[], related: (files: Pick<FileStore, 'read'>) => Promise<FileChange[]>): Promise<SettingsDetail[]> {
    if (!mutations.length || new Set(mutations.map((mutation) => mutation.id)).size !== mutations.length) throw new Error('A settings transaction requires distinct document IDs.')
    for (const mutation of mutations) assertScope('global', mutation.id)
    return within('global', null, async (store, global) => {
      const existing = mutations.map((mutation) => {
        const current = detail('global', mutation.id, global)
        if (current.source !== mutation.expectedSource) throw new Error('Service settings changed. Reload setup before applying this change.')
        return current
      })
      let next = global
      for (let index = 0; index < mutations.length; index++) {
        const mutation = mutations[index]
        const source = encodeSettingsDocument({ ...existing[index], value: mutation.mutate(clone(existing[index].value)) })
        next = await savedState('global', mutation.id, source, next, undefined, false)
      }
      // Cross-document invariants see the complete candidate set, never intermediate edits.
      await validate(next.documents)
      const files = await related({ read: store.read.bind(store) })
      for (const file of files) if (cleanStorePath(file.path) !== file.path || !/^(private|state)\//.test(file.path)) throw new Error('Related global data must stay in its own private or state namespace.')
      const changes = [...stateChanges(global, next), ...files]
      if (new Set(changes.map((change) => change.path)).size !== changes.length) throw new Error('A transaction cannot update the same file twice.')
      await applyChanges(store, changes)
      return mutations.map((mutation) => detail('global', mutation.id, next))
    })
  }

  return {
    initialize,
    synchronizeGlobal,
    invalidate,
    async readGlobalWithFiles(read) {
      return within('global', null, async (store) => {
        for (let attempt = 0; attempt < desktopBootstrap.settings.readAttempts; attempt++) {
          const revision = await store.revision?.()
          const state = await load(store)
          await validate(state.documents)
          const result = await read([...effectiveDocuments(state).values()].map(clone), { read: store.read.bind(store) })
          const after = await store.revision?.()
          const current = await deps.global()
          if (store.key !== current.key || store.incarnation !== current.incarnation) throw new Error('The global store changed while reading its configuration. Try again.')
          if (revision === after) return result
          invalidate(store.key)
        }
        throw new Error('The global configuration changed repeatedly while reading it. Try again.')
      })
    },
    updateGlobalDocumentsWithFiles,
    async updateGlobalWithFiles(id, expectedSource, mutate, related) {
      return (await updateGlobalDocumentsWithFiles([{ id, expectedSource, mutate }], related))[0]
    },
    async list(scope) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      // the global page is where shipped documents are reviewed: a seed changed since the process started (a dev server left
      // running while defaultSettings move on) upgrades here too, not only at initialization
      if (scope === 'global') await (initialized = synchronizeGlobal().catch((error) => { initialized = null; throw error }))
      return within(scope, workspace, async (_store, global, _workspaceStore, local) => listDetails(scope, global, local))
    },
    async snapshot(scope) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      return within(scope, workspace, async (_store, global, _workspaceStore, local) => [...effectiveDocuments(global, local).values()].map(clone))
    },
    async read(scope, id) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      assertScope(scope, id)
      return within(scope, workspace, async (_store, global, _workspaceStore, local) => detail(scope, id, global, local))
    },
    async save(scope, id, source, expectedSource) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      assertScope(scope, id)
      return within(scope, workspace, async (store, global, localStore, local) => {
        if (expectedSource !== undefined && detail(scope, id, global, local).source !== expectedSource) {
          throw new Error('These settings changed since this draft was loaded. Review the latest saved settings before saving again.')
        }
        const next = await savedState(scope, id, source, global, local)
        await commit(scope === 'global' ? store : localStore!, scope === 'global' ? global : local!, next)
        return scope === 'global' ? detail(scope, id, next) : detail(scope, id, global, next)
      })
    },
    async update(scope, id, mutate) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      assertScope(scope, id)
      return within(scope, workspace, async (store, global, localStore, local) => {
        const current = detail(scope, id, global, local)
        const value = await mutate(clone(current.value), clone(current), [...effectiveDocuments(global, local).values()].map(clone))
        const next = await savedState(scope, id, encodeSettingsDocument({ ...current, value }), global, local)
        await commit(scope === 'global' ? store : localStore!, scope === 'global' ? global : local!, next)
        return scope === 'global' ? detail(scope, id, next) : detail(scope, id, global, next)
      })
    },
    async reset(scope, id) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      assertScope(scope, id)
      if (scope === 'workspace' && !workspace) throw new StorageLockedError('Open a workspace to reset its settings.')
      const incoming = scope === 'global' ? await sourceDocuments() : null
      if (scope === 'workspace') await initialize()
      const globalStore = await deps.global()
      return createFiles(globalStore).serial(async () => {
        const global = scope === 'global' ? null : await load(globalStore)
        if (global) await validate(global.documents)
        const store = scope === 'global' ? globalStore : workspace!
        const repair = async () => {
          const path = `settings/${id}.${id.startsWith('agents/') ? 'md' : 'json'}`
          const paths = await rawSettingsPaths(store)
          const parent = scope === 'global' ? incoming!.get(id) : global!.documents.get(id)
          if (!parent && !paths.includes(path)) throw new Error(`Unknown settings document: ${id}`)
          const before = await loadWithout(store, id)
          let next = clone(before)
          if (scope === 'global') {
            if (parent) {
              next.documents.set(id, parent)
              next.metadata.set(id, { format: 1, baseline: await baseline(parent), conflicts: [] })
            }
            if (!next.broadcast.epoch) next.broadcast.epoch = crypto.randomUUID()
            await validate(next.documents)
          } else next = await reconciledWorkspace(global!, next)
          const changes = new Map<string, Change>([
            [path, { path, bytes: null, type: 'application/json', maxBytes: MAX_METADATA_BYTES }],
            [metadataFile(id), { path: metadataFile(id), bytes: null, type: 'application/json', maxBytes: MAX_METADATA_BYTES }],
          ])
          for (const change of stateChanges(before, next)) changes.set(change.path, change)
          await applyChanges(store, [...changes.values()])
          if (scope === 'global') {
            if (!defaults.size) defaults = incoming!
            else if (parent) defaults.set(id, parent)
            else defaults.delete(id)
            return next.documents.has(id) ? detail(scope, id, next) : null
          }
          return global!.documents.has(id) ? detail(scope, id, global!, next) : null
        }
        if (scope === 'global') return repair()
        if (workspace!.key === globalStore.key) throw new Error('Global settings and workspace settings must use different stores.')
        return createFiles(workspace!).serial(repair)
      })
    },
    async restore(scope) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      assertScope(scope)
      if (scope === 'workspace' && !workspace) throw new StorageLockedError('Open a workspace to restore its settings.')
      const incoming = scope === 'global' ? await sourceDocuments() : null
      if (scope === 'workspace') await initialize()
      const store = await deps.global()
      return createFiles(store).serial(async () => {
        if (scope === 'global') {
          const next = emptyState()
          next.broadcast = await recoveryBroadcast(store)
          if (!next.broadcast.epoch) next.broadcast.epoch = crypto.randomUUID()
          for (const [id, document] of incoming!) {
            next.documents.set(id, document)
            next.metadata.set(id, { format: 1, baseline: await baseline(document), conflicts: [] })
          }
          await validate(next.documents)
          await replaceSettings(store, next)
          defaults = incoming!
          initialized = Promise.resolve()
          return listDetails(scope, next)
        }
        if (workspace!.key === store.key) throw new Error('Global settings and workspace settings must use different stores.')
        const global = await load(store)
        await validate(global.documents)
        return createFiles(workspace!).serial(async () => {
          const next = emptyState()
          next.broadcast = { ...global.broadcast, documents: {} }
          await validate(effectiveDocuments(global, next))
          await replaceSettings(workspace!, next)
          return listDetails(scope, global, next)
        })
      })
    },
    async resolve(scope, id, choice) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      assertScope(scope, id)
      if (choice !== 'current' && choice !== 'incoming') throw new Error('Invalid settings conflict choice.')
      return within(scope, workspace, async (store, global, localStore, local) => {
        const before = scope === 'global' ? global : local!
        const next = clone(before)
        const current = requireDocument(next.documents, id)
        const meta = next.metadata.get(id)!
        if (meta.conflicts.length) {
          if (choice === 'incoming') {
            if (meta.incoming === null) {
              next.documents.delete(id)
              next.metadata.delete(id)
            } else {
              if (!meta.incoming) throw new Error('The settings conflict has no incoming source.')
              next.documents.set(id, acceptIncomingSettingsConflicts(current, decodeSettingsDocument(current.path, meta.incoming.source), meta.conflicts))
            }
          }
          if (next.documents.has(id)) next.metadata.set(id, { format: 1, baseline: meta.baseline, conflicts: [], ...(meta.incoming === null ? { incoming: null } : {}) })
          await validate(scope === 'global' ? next.documents : effectiveDocuments(global, next))
          await commit(scope === 'global' ? store : localStore!, before, next)
        }
        if (scope === 'global') return next.documents.has(id) ? detail(scope, id, next) : null
        return next.documents.has(id) || global.documents.has(id) ? detail(scope, id, global, next) : null
      })
    },
    async export(scope) {
      const workspace = scope === 'workspace' ? deps.workspace() : null
      return within(scope, workspace, async (_store, global, _localStore, local) => {
        const documents = effectiveDocuments(global, local)
        await validate(documents)
        return Object.fromEntries([...documents.values()].sort((a, b) => a.path < b.path ? -1 : a.path > b.path ? 1 : 0).map((document) => [document.path, document.source]))
      })
    },
    async promoteWorkspace(ids) {
      const workspace = deps.workspace()
      return within('workspace', workspace, async (store, global, localStore, local) => {
        const next = clone(global)
        const chosen = selectedIds(global, ids)
        for (const id of chosen) {
          const current = detail('workspace', id, global, local)
          const parent = requireDocument(defaults, id)
          const version = requireDocument(global.documents, id).version
          next.documents.set(id, decodeSettingsDocument(current.path, encodeSettingsDocument({ ...current, version })))
          next.metadata.set(id, { format: 1, baseline: await baseline(parent), conflicts: [] })
        }
        await validate(next.documents)
        await commit(store, global, next)
        const reconciled = await prepareWorkspace(next, localStore!)
        return chosen.map((id) => detail('workspace', id, next, reconciled))
      })
    },
    async applyGlobalToWorkspaces(ids) {
      const workspace = deps.workspace()
      await within('global', null, async (store, global) => {
        const selected = selectedIds(global, ids)
        if (!selected.length) return
        if (!Number.isSafeInteger(global.broadcast.generation + 1)) throw new Error('Settings broadcast generation limit reached.')
        const next = clone(global)
        next.broadcast.generation++
        for (const id of selected) Object.defineProperty(next.broadcast.documents, id, { value: next.broadcast.generation, enumerable: true, writable: true, configurable: true })
        await commit(store, global, next)
        if (workspace) {
          if (workspace.key === store.key) throw new Error('Global settings and workspace settings must use different stores.')
          try {
            await createFiles(workspace).serial(async () => { await prepareWorkspace(next, workspace) })
          } catch (error) {
            // The broadcast is already durable; a locked workspace consumes it after its next unlock.
            if (!(error instanceof StorageLockedError)) throw error
          }
        }
      })
    },
  }
}
