import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Columns2, RotateCcw, Save, TriangleAlert, Upload, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { CodeDiff } from '~/components/code/code-diff'
import { CodeEditor, type CodeEditorHandle } from '~/components/code/code-editor'
import { Resizer } from '~/components/dock/resizer'
import { Button } from '~/components/ui/button'
import { ConfirmDialog } from '~/components/ui/confirm-dialog'
import { validateAgentDoc } from '~/lib/agent-docs/catalog'
import { promoteWorkspaceSettings, resetSetting, resolveSetting, saveSetting, settingQuery } from '~/lib/settings-engine/api'
import { decodeSettingsDocument, encodeSettingsDocument, SETTINGS_SCHEMA } from '~/lib/settings-engine/documents'
import type { SettingsConflictValue, SettingsDetail, SettingsScope } from '~/lib/settings-engine/types'
import { cn } from '~/lib/utils'
import { workspaceSessionQuery } from '~/lib/workspaces/api'
import { useRemembered } from '~/store/app-store'
import { clearSettingsDraft, getSettingsDraft, keepSettingsDraft } from '~/store/settings-drafts'
import { settingPresentation, type JsonValue } from './editor-model'
import { JsonSettingsEditor } from './json-editor'
import { AgentDocEditor } from './agent-doc-editor'
import { MarkdownSettingsPreview } from './markdown-preview'
import { useCatalog } from '~/lib/catalog/context'
import { usePolicies } from '~/lib/policies/context'
import { settingsSchemaFor } from '~/lib/settings-engine/schemas'
import { schemaIssues, type SchemaIssue } from './schema-fields'
import { errorMessage, plural } from '~/lib/format'
import { useHotkeys } from '~/lib/hooks/use-hotkeys'
import { LoadingLine } from '~/components/ui/empty-state'
import { ErrorLine } from '~/components/ui/alert'
import { Badge } from '~/components/ui/badge'

type EditorMode = 'guided' | 'source' | 'preview' | 'split' | 'side-by-side'
/** JSON documents: the structured editor (GUI) first. Agent documents: the guided editor first, the rendered preview, the Markdown source. */
const jsonModes: { value: EditorMode; label: string }[] = [
  { value: 'preview', label: 'GUI' }, { value: 'source', label: 'Source' },
  { value: 'split', label: 'Split' }, { value: 'side-by-side', label: 'Side by side' },
]
const markdownModes: { value: EditorMode; label: string }[] = [
  { value: 'guided', label: 'Edit' }, { value: 'preview', label: 'Preview' },
  { value: 'source', label: 'Source' }, { value: 'side-by-side', label: 'Source and preview' },
]
const sideBySideMinWidth = 760

function conflictText(entry: SettingsConflictValue) {
  if (!entry.exists) return 'Value removed'
  return typeof entry.value === 'string' ? entry.value : JSON.stringify(entry.value, null, 2) ?? 'No value'
}

function sourceVersion(path: string, source: unknown, fallback: number): number {
  if (typeof source !== 'string') return fallback
  try { return decodeSettingsDocument(path, source).version } catch { return fallback }
}

/**
 * `locked`: a developer document (Advanced) opens read-only, with a warning and an explicit "Edit anyway".
 */
export function SettingsDocumentEditor({ scope, id, className, onClose, locked = false }: { scope: SettingsScope; id: string; className?: string; onClose?: () => void; locked?: boolean }) {
  const session = useQuery({ ...workspaceSessionQuery, enabled: scope === 'workspace' })
  const active = session.data?.active ?? null
  if (scope === 'workspace' && session.isPending) return <LoadingLine what="workspace" className="p-5 text-small" />
  if (scope === 'workspace' && !active) return <p className="p-5 text-small text-muted-foreground">Open a workspace to edit its settings.</p>
  const draftKey = `${scope}:${scope === 'workspace' ? active!.storeId : 'global'}:${id}`
  return <DocumentEditor key={draftKey} scope={scope} id={id} storeId={scope === 'workspace' ? active?.storeId : undefined} draftKey={draftKey} className={className} onClose={onClose} locked={locked} />
}

function DocumentEditor({ scope, id, storeId, draftKey, className, onClose, locked }: { scope: SettingsScope; id: string; storeId?: string; draftKey: string; className?: string; onClose?: () => void; locked: boolean }) {
  const catalog = useCatalog()
  const policies = usePolicies()
  const queryClient = useQueryClient()
  const [removed, setRemoved] = useState(false)
  const detailQuery = useQuery({ ...settingQuery(scope, id, storeId), enabled: !removed && (scope === 'global' || Boolean(storeId)) })
  const detail = detailQuery.data
  const [source, setSource] = useState('')
  const [baseline, setBaseline] = useState('')
  const [ready, setReady] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [compare, setCompare] = useState(false)
  const [resetOpen, setResetOpen] = useState(false)
  const [promoteOpen, setPromoteOpen] = useState(false)
  const markdown = id.startsWith('agents/')
  const modes = markdown ? markdownModes : jsonModes
  const [rememberedMode, setMode] = useRemembered(markdown ? 'settings-engine.editor.mode.markdown' : 'settings-engine.editor.mode', modes[0]!.value)
  const [search] = useRemembered('workspace.search')
  const mode = modes.some((item) => item.value === rememberedMode) ? rememberedMode as EditorMode : modes[0]!.value
  // Advanced: read-only until the user chooses to edit (kept while this document is open).
  const [unlocked, setUnlocked] = useState(false)
  const readOnly = locked && !unlocked
  const editor = useRef<CodeEditorHandle>(null)
  const container = useRef<HTMLDivElement>(null)
  const panes = useRef<HTMLDivElement>(null)
  const [wide, setWide] = useState(false)
  const [sourceRatio, setSourceRatio] = useState(0.5)
  const dirty = ready && source !== baseline
  const resetLabel = scope === 'global' ? 'Restore shipped defaults' : 'Restore global defaults'

  useEffect(() => {
    if (!ready || !container.current) return
    const observer = new ResizeObserver(([entry]) => setWide(entry.contentRect.width >= sideBySideMinWidth))
    observer.observe(container.current)
    return () => observer.disconnect()
  }, [ready])

  useEffect(() => {
    if (!detail) return
    if (!ready) {
      const draft = getSettingsDraft(draftKey)
      setSource(draft?.source ?? detail.source)
      setBaseline(draft?.baseline ?? detail.source)
      setReady(true)
    } else if (!dirty && baseline !== detail.source) {
      setSource(detail.source)
      setBaseline(detail.source)
    }
  }, [detail, draftKey, ready, dirty, baseline])

  const decoded = useMemo(() => {
    if (!detail || !ready) return { document: null, decodeError: null as string | null }
    try {
      return { document: decodeSettingsDocument(detail.path, source), decodeError: null }
    } catch (cause) {
      return { document: null, decodeError: errorMessage(cause) }
    }
  }, [detail, ready, source])

  // Controls (choices, bounds, kinds) come from the document's schema for the current catalog, policies and custom providers.
  const appSettingsValue = id === 'app/settings' && decoded.document?.kind === 'json' ? decoded.document.value : undefined
  const schema = useMemo(() => settingsSchemaFor(id, catalog, policies, appSettingsValue), [id, catalog, policies, appSettingsValue])

  const parsed = useMemo(() => {
    if (!detail || !ready) return { document: null, problems: [] as string[], issues: [] as SchemaIssue[] }
    if (decoded.decodeError || !decoded.document) {
      return { document: null, problems: decoded.decodeError ? [decoded.decodeError] : [], issues: [] }
    }
    const document = decoded.document
    // JSON values are checked against the same schema saving uses; the structured editor marks the rows
    const issues = document.kind === 'json' ? schemaIssues(schema, document.value) : []
    const problems = document.kind === 'markdown' && document.id.startsWith('agents/')
      ? validateAgentDoc(document.id.slice(7), document.value as string, catalog)
      : issues.map((issue) => issue.path.length ? `${issue.path.join(' › ')}: ${issue.message}` : issue.message)
    return { document, problems, issues }
  }, [detail, ready, decoded, catalog, schema])

  function change(next: string) {
    setSource(next)
    setError('')
    keepSettingsDraft(draftKey, next, baseline)
  }

  async function refresh(result?: SettingsDetail | null) {
    if (result === null) {
      clearSettingsDraft(draftKey)
      setRemoved(true)
      queryClient.removeQueries({ queryKey: settingQuery(scope, id, storeId).queryKey, exact: true })
      onClose?.()
    }
    if (result) {
      queryClient.setQueryData(settingQuery(scope, id, storeId).queryKey, result)
      setSource(result.source)
      setBaseline(result.source)
      clearSettingsDraft(draftKey)
    }
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ['settings-engine'] }),
      queryClient.invalidateQueries({ queryKey: ['agent-docs'] }),
      queryClient.invalidateQueries({ queryKey: ['workspace'] }),
      queryClient.invalidateQueries({ queryKey: ['app-settings'] }),
      queryClient.invalidateQueries({ queryKey: ['app-catalog'] }),
      queryClient.invalidateQueries({ queryKey: ['policies'] }),
      queryClient.invalidateQueries({ queryKey: ['service-connections'] }),
      queryClient.invalidateQueries({ queryKey: ['setup'] }),
    ])
  }

  const stale = Boolean(detail && dirty && detail.source !== baseline)
  async function save() {
    if (!dirty || busy || parsed.problems.length || stale || detail?.conflicts.length) return
    setBusy(true)
    setError('')
    try { await refresh(await saveSetting({ data: { scope, id, storeId, source, baseline } })) }
    catch (cause) {
      setError(errorMessage(cause))
      void queryClient.invalidateQueries({ queryKey: settingQuery(scope, id, storeId).queryKey, exact: true })
    }
    finally { setBusy(false) }
  }

  useHotkeys({ 'Mod+s': (event) => { event.preventDefault(); void save() } }, { target: 'window', ignoreInputs: false })

  async function resolve(choice: 'current' | 'incoming') {
    setBusy(true)
    setError('')
    try { await refresh(await resolveSetting({ data: { scope, id, storeId, choice } })) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { setBusy(false) }
  }

  function discard() {
    if (!detail) return
    setSource(detail.source)
    setBaseline(detail.source)
    clearSettingsDraft(draftKey)
    setError('')
  }

  if (removed) return <p className="p-5 text-small text-muted-foreground">This retired settings document has been removed.</p>
  if (detailQuery.isError) return <ErrorLine variant="page" message={errorMessage(detailQuery.error)} onRetry={() => void detailQuery.refetch()} />
  if (!detail || !ready) return <LoadingLine what="document" className="p-5 text-small" />
  const { title } = settingPresentation(detail, catalog)
  const inheritedLabel = scope === 'global' ? 'Shipped defaults' : 'Global defaults'
  const incomingVersion = sourceVersion(detail.path, detail.defaultSource, detail.version)
  const document = parsed.document
  const defaultBody = (() => { try { const value = decodeSettingsDocument(detail.path, detail.defaultSource).value; return typeof value === 'string' ? value : null } catch { return null } })()
  const showSource = mode !== 'preview' && mode !== 'guided'
  const showPreview = mode !== 'source' && mode !== 'guided'
  const horizontal = mode === 'side-by-side'
  const tracks = `${sourceRatio}fr 4px ${1 - sourceRatio}fr`
  const paneStyle = showSource && showPreview ? horizontal
    ? { gridTemplateColumns: `minmax(20rem, ${sourceRatio}fr) 4px minmax(20rem, ${1 - sourceRatio}fr)`, minWidth: sideBySideMinWidth }
    : { gridTemplateRows: tracks } : undefined
  function resize(delta: number) {
    const bounds = panes.current?.getBoundingClientRect()
    const size = horizontal ? bounds?.width : bounds?.height
    if (size) setSourceRatio((ratio) => Math.max(0.2, Math.min(0.8, ratio + delta / size)))
  }

  return <div ref={container} className={cn('@container flex h-full min-h-0 min-w-0 flex-col bg-background', className)}>
    <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-border px-3 py-2">
      <span className="min-w-0 truncate font-serif text-ui font-semibold">{title}</span>
      {dirty ? <span aria-label="Unsaved changes" className="size-1.5 rounded-full bg-primary" /> : null}
      <Badge shape="pill">{detail.inherited ? `Inherited · ${inheritedLabel}` : scope === 'global' ? 'Global customization' : 'Workspace override'}</Badge>
      {detail.conflicts.length ? <Badge tone="bad" shape="pill">{plural(detail.conflicts.length, 'conflict')}</Badge> : null}
      <div className="ml-auto flex flex-wrap items-center gap-1.5">
        <Button size="xs" variant={compare ? 'secondary' : 'outline'} aria-pressed={compare} onClick={() => setCompare(!compare)}><Columns2 className="size-3" />Compare defaults</Button>
        {scope === 'workspace' ? <Button size="xs" variant="outline" disabled={busy || dirty || Boolean(detail.conflicts.length)} onClick={() => setPromoteOpen(true)}><Upload className="size-3" />Promote to global</Button> : null}
        <Button size="xs" variant="outline" disabled={busy} onClick={() => setResetOpen(true)}><RotateCcw className="size-3" />{resetLabel}</Button>
        <Button size="xs" variant="outline" disabled={!dirty || busy} onClick={discard}>Discard</Button>
        <Button size="xs" disabled={readOnly || !dirty || busy || parsed.problems.length > 0 || stale || Boolean(detail.conflicts.length)} onClick={() => void save()}><Save className="size-3" />{busy ? 'Saving…' : 'Save'}</Button>
        {onClose ? <Button size="icon-sm" variant="ghost" aria-label="Close settings document" onClick={onClose}><X className="size-3.5" /></Button> : null}
      </div>
    </header>
    <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-border px-3 py-2 text-small text-muted-foreground">
      <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Editor view">{modes.map(({ value, label }) => <Button key={value} size="xs" variant={!compare && mode === value ? 'secondary' : 'ghost'} aria-pressed={!compare && mode === value} onClick={() => { setMode(value); setCompare(false) }}>{label}</Button>)}</div>
      <span className="font-mono" title="Document path">{detail.path}</span>
      <span title="Read-only document metadata">{SETTINGS_SCHEMA} · version {document?.version ?? detail.version}</span>
    </div>
    {readOnly ? <div role="note" className="flex shrink-0 flex-wrap items-center gap-2 border-b border-amber-500/30 bg-amber-500/10 px-3 py-2 text-small">
      <TriangleAlert className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
      <span className="min-w-0 flex-1">Developer document: AIStudio's code depends on its exact shape, so it opens read-only. Editing it can break features; <span className="font-medium">{resetLabel}</span> undoes any change.</span>
      <Button size="xs" variant="outline" onClick={() => setUnlocked(true)}>Edit anyway</Button>
    </div> : null}
    {scope === 'workspace' && detail.inherited ? <p className="shrink-0 border-b border-border px-3 py-2 text-small text-muted-foreground">This document follows global defaults. Saving creates this workspace's override.</p> : null}
    {error || parsed.problems.length ? <div role="alert" className="shrink-0 border-b border-border bg-destructive/10 px-3 py-2 text-small text-destructive">{[...(error ? [error] : []), ...parsed.problems].map((problem, index) => <p key={index} className="whitespace-pre-wrap">{problem}</p>)}</div> : null}
    {stale ? <div role="alert" className="shrink-0 border-b border-border bg-muted/30 px-3 py-2 text-small"><p>Saved settings changed while this draft was open. Compare before replacing either version.</p><div className="mt-2 flex gap-2"><Button size="xs" variant="outline" onClick={discard}>Load saved settings</Button><Button size="xs" variant="outline" onClick={() => { setBaseline(detail.source); keepSettingsDraft(draftKey, source, detail.source) }}>Keep this draft</Button></div></div> : null}
    {detail.conflicts.length ? <section aria-label="Settings conflicts" className="max-h-[45%] shrink-0 space-y-3 overflow-auto border-b border-border bg-muted/20 p-3">
      <p className="text-small font-medium">The inherited document changed. Choose which conflicting values to keep.</p>
      {detail.conflicts.map((conflict, index) => <div key={`${conflict.path}:${index}`} className="space-y-2">
        <p className="font-mono text-small">{conflict.kind === 'source-version' ? 'Document version' : conflict.path || 'Document'}</p>
        <div className="grid grid-cols-1 gap-2 @[760px]:grid-cols-2">{(['current', 'incoming'] as const).map((side) => <div key={side} className="min-w-0 rounded border border-border bg-background p-2"><p className="mb-1 text-small font-medium">{side === 'current' ? 'Current saved value' : 'Incoming default'} <span className="font-normal text-muted-foreground">· version {conflict.kind === 'source-version' ? sourceVersion(detail.path, conflict[side].value, side === 'current' ? detail.version : incomingVersion) : side === 'current' ? detail.version : incomingVersion}</span></p><pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-small">{conflictText(conflict[side])}</pre></div>)}</div>
      </div>)}
      {dirty ? <p className="text-small text-muted-foreground">Discard unsaved edits before resolving the saved conflicts.</p> : null}
      <div className="flex flex-wrap gap-2"><Button size="xs" variant="outline" disabled={busy || dirty} onClick={() => void resolve('current')}>Keep current values</Button><Button size="xs" disabled={busy || dirty} onClick={() => void resolve('incoming')}>Use incoming defaults</Button></div>
    </section> : null}
    {!compare && horizontal && !wide ? <p className="shrink-0 border-b border-border px-3 py-1.5 text-small text-muted-foreground">Scroll horizontally to view both panes, or choose Split to stack them.</p> : null}
    {!compare && mode === 'guided' ? <div className="min-h-0 flex-1">{document
      ? <AgentDocEditor id={id} value={document.value as string} defaultValue={defaultBody} disabled={busy || readOnly} onChange={(value) => { try { change(encodeSettingsDocument({ ...document, value })) } catch (cause) { setError(errorMessage(cause)) } }} />
      : <p className="p-5 text-small text-muted-foreground">Correct the source errors to restore the editor.</p>}</div>
    : compare ? <CodeDiff original={detail.defaultSource} modified={source} inline={!wide} language={detail.kind === 'json' ? 'json' : 'markdown'} ariaLabel={`${title} compared with ${inheritedLabel}`} className="min-h-0 flex-1" /> : <div className="min-h-0 min-w-0 flex-1 overflow-x-auto overflow-y-hidden"><div ref={panes} style={paneStyle} data-editor-layout={horizontal ? 'side-by-side' : mode} className="grid h-full min-h-0 min-w-full">
      {showSource ? <section className="flex min-h-0 min-w-0 flex-col overflow-hidden border-border" aria-label="Settings source"><p className="shrink-0 border-b border-border px-3 py-1 text-[10px] uppercase tracking-wide text-muted-foreground">Source</p><CodeEditor ref={editor} value={source} onChange={change} language={detail.kind === 'json' ? 'json' : 'markdown'} onSave={() => void save()} readOnly={busy || readOnly} highlight={scope === 'workspace' ? search : ''} ariaLabel={`${title} source editor`} className="min-h-0 flex-1" /></section> : null}
      {showSource && showPreview ? <Resizer orientation={horizontal ? 'x' : 'y'} onDelta={resize} className={horizontal ? 'h-full' : 'w-full'} /> : null}
      {showPreview ? <section className={cn('flex min-h-0 min-w-0 flex-col overflow-hidden', showSource && 'border-l border-t border-border')} aria-label="Settings preview">{detail.kind === 'json' ? null : <p className="shrink-0 border-b border-border px-3 py-1 text-[10px] uppercase tracking-wide text-muted-foreground">Rendered preview</p>}<div className="min-h-0 flex-1">{document ? document.kind === 'json'
        ? <JsonSettingsEditor value={document.value as JsonValue} disabled={busy || readOnly} stateKey={`settings-engine.tree.${scope}:${id}`} documentId={id} schema={schema} issues={parsed.issues} onChange={(value) => { try { change(encodeSettingsDocument({ ...document, value: value as Record<string, unknown> })) } catch (cause) { setError(errorMessage(cause)) } }} />
        : <MarkdownSettingsPreview key={id} id={id} value={document.value as string} onInsert={showSource ? (text) => editor.current?.insertText(text) : undefined} />
        : <p className="p-5 text-small text-muted-foreground">Correct the source errors to restore the preview.</p>}</div></section> : null}
    </div></div>}
    <ConfirmDialog open={resetOpen} onOpenChange={setResetOpen} title={`${resetLabel}?`} description={`Replace this document and any unsaved draft with ${scope === 'global' ? 'the shipped disk defaults' : 'the current global defaults'}.`} confirmLabel="Restore" onConfirm={async () => { await refresh(await resetSetting({ data: { scope, id, storeId } })); setError('') }} />
    <ConfirmDialog open={promoteOpen} onOpenChange={setPromoteOpen} title="Promote this document to global defaults?" description="This workspace's saved document will become the global default for this setting. Application credentials are not included." confirmLabel="Promote" onConfirm={async () => { if (!storeId) throw new Error('Open a workspace first.'); await promoteWorkspaceSettings({ data: { storeId, ids: [id] } }); await refresh() }} />
  </div>
}
