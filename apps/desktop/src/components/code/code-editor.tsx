/**
 * Editable Monaco component: markdown by default, Ctrl/Cmd+S runs `onSave`,
 * and an imperative handle inserts text at the cursor (used by the agent docs
 * editor's "Sections" panel to insert `{{value}}`). Sibling of
 * code-viewer.tsx: shares its lazy loader and app theme.
 */
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { isDark } from '~/lib/theme'
import { cn } from '~/lib/utils'
import { useApp } from '~/store/app-store'
import { applyMonacoTheme, loadMonaco, type Monaco } from './monaco'
import { useMonacoAriaContainer } from './monaco-accessibility'

export type CodeEditorHandle = {
  /** Inserts text at the cursor (replacing the selection, if any) and focuses the editor. */
  insertText: (text: string) => void
  focus: () => void
}

export interface CodeEditorProps {
  value: string
  onChange: (value: string) => void
  language?: string
  readOnly?: boolean
  /** Ctrl/Cmd+S while the editor has focus. */
  onSave?: () => void
  /** Text to mark everywhere it occurs (case-insensitive); the first occurrence is scrolled into view when it changes. */
  highlight?: string
  ariaLabel?: string
  className?: string
  /** The text size in pixels (default: the app's monospace size); prose reads better larger. */
  fontSize?: number
  /** false: no line numbers (prose, not code). */
  lineNumbers?: boolean
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

export const CodeEditor = forwardRef<CodeEditorHandle, CodeEditorProps>(function CodeEditor(
  { value, onChange, language = 'markdown', readOnly = false, onSave, highlight = '', ariaLabel, className, fontSize, lineNumbers = true },
  ref,
) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const ariaContainer = useMonacoAriaContainer()
  const theme = useApp((state) => state.theme)
  const [ready, setReady] = useState(false)

  // Latest props, read from callbacks that outlive a single render (the
  // model's change listener, the save command) so a stale closure never wins.
  const valueRef = useRef(value)
  const languageRef = useRef(language)
  const readOnlyRef = useRef(readOnly)
  const onChangeRef = useRef(onChange)
  const onSaveRef = useRef(onSave)
  valueRef.current = value
  languageRef.current = language
  readOnlyRef.current = readOnly
  onChangeRef.current = onChange
  onSaveRef.current = onSave

  const editor = useRef<ReturnType<Monaco['editor']['create']> | null>(null)
  const model = useRef<ReturnType<Monaco['editor']['createModel']> | null>(null)
  const changeListener = useRef<{ dispose: () => void } | null>(null)

  // Create the editor once. Later value/language/readOnly changes update the
  // existing model/instance in the effects below instead of recreating it.
  useEffect(() => {
    if (!ariaContainer) return
    let disposed = false
    loadMonaco().then((monaco) => {
      if (disposed || !containerRef.current || !ariaContainer.isConnected) return
      const textModel = monaco.editor.createModel(valueRef.current, languageRef.current)
      const instance = monaco.editor.create(containerRef.current, {
        ariaContainerElement: ariaContainer,
        model: textModel,
        readOnly: readOnlyRef.current,
        minimap: { enabled: false },
        wordWrap: 'on',
        lineNumbers: lineNumbers ? 'on' : 'off',
        folding: true,
        scrollBeyondLastLine: false,
        renderLineHighlight: 'line',
        contextmenu: true,
        fontFamily: cssVar('--font-mono-family'),
        fontSize: fontSize ?? (Number.parseFloat(cssVar('--text-mono-size')) || 12.5),
        padding: { top: 8, bottom: 8 },
        automaticLayout: true,
        stickyScroll: { enabled: false },
        guides: { indentation: true },
        overviewRulerLanes: 0,
      })
      changeListener.current = textModel.onDidChangeContent(() => {
        if (!textModel.isDisposed()) onChangeRef.current(textModel.getValue())
      })
      instance.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.KeyS, () => onSaveRef.current?.())
      model.current = textModel
      editor.current = instance
      setReady(true)
    })
    return () => {
      disposed = true
      changeListener.current?.dispose()
      changeListener.current = null
      editor.current?.dispose()
      model.current?.dispose()
      editor.current = null
      model.current = null
    }
    // A new accessibility boundary means the unlocked UI was replaced.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ariaContainer])

  // Keep the model in sync without recreating the editor. A controlled value
  // (the normal case: onChange already updated the caller's state, so this
  // sees its own edit reflected back) is a no-op; an external change (load,
  // Discard, Revert, a draft restored) replaces the model's text.
  useEffect(() => {
    const textModel = model.current
    if (!textModel || textModel.isDisposed()) return
    loadMonaco().then((monaco) => {
      if (textModel.isDisposed()) return
      if (textModel.getValue() !== value) textModel.setValue(value)
      if (textModel.getLanguageId() !== language) monaco.editor.setModelLanguage(textModel, language)
    })
  }, [value, language])

  useEffect(() => {
    editor.current?.updateOptions({ readOnly })
  }, [readOnly])

  // Mark every occurrence of `highlight`; reveal the first when the term (or the editor) changes, not on each edit.
  const marks = useRef<{ clear: () => void } | null>(null)
  const revealedFor = useRef<string | null>(null)
  useEffect(() => {
    const instance = editor.current
    const textModel = model.current
    if (!ready || !instance || !textModel || textModel.isDisposed()) return
    marks.current?.clear()
    const term = highlight.trim()
    if (!term) {
      revealedFor.current = null
      return
    }
    const matches = textModel.findMatches(term, false, false, false, null, false)
    marks.current = instance.createDecorationsCollection(matches.map((match) => ({ range: match.range, options: { inlineClassName: 'agent-doc-match' } })))
    if (matches.length && revealedFor.current !== term) {
      instance.revealRangeInCenter(matches[0].range)
      revealedFor.current = term
    }
  }, [ready, highlight, value])

  // Theme follows the app; see code-viewer.tsx for why this watches the
  // <html> class directly instead of racing the shell's own effect.
  useEffect(() => {
    const sync = () => applyMonacoTheme(isDark(theme))
    sync()
    const observer = new MutationObserver(sync)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    let media: MediaQueryList | null = null
    if (theme === 'system') {
      media = globalThis.matchMedia('(prefers-color-scheme: dark)')
      media.addEventListener('change', sync)
    }
    return () => {
      observer.disconnect()
      media?.removeEventListener('change', sync)
    }
  }, [theme])

  useImperativeHandle(ref, () => ({
    insertText: (text) => {
      const instance = editor.current
      const textModel = model.current
      const selection = instance?.getSelection()
      if (!instance || !textModel || !selection) return
      instance.executeEdits('insert-value', [{ range: selection, text, forceMoveMarkers: true }])
      instance.focus()
    },
    focus: () => editor.current?.focus(),
  }), [])

  return (
    <div className={cn('relative h-full min-h-0 w-full', className)} aria-label={ariaLabel}>
      <pre
        className={cn(
          'absolute inset-0 overflow-auto whitespace-pre-wrap p-2 font-mono text-tree text-muted-foreground',
          ready && 'hidden',
        )}
      >
        {value}
      </pre>
      <div ref={containerRef} className={cn('absolute inset-0', !ready && 'hidden')} />
    </div>
  )
})
