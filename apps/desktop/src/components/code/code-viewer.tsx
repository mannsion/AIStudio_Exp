/**
 * Read-only code/JSON viewer built on Monaco.
 *
 * Monaco is heavyweight and browser-only, so this renders a plain `<pre>`
 * fallback on the server and until the real editor has loaded, then swaps
 * in Monaco inside a `useEffect`. It stays read-only everywhere: this is a
 * viewer for things like job payloads, hero JSON, and workflow files, not
 * an authoring surface.
 */
import { useEffect, useRef, useState } from 'react'
import { isDark } from '~/lib/theme'
import { cn } from '~/lib/utils'
import { useApp } from '~/store/app-store'
import { applyMonacoTheme, loadMonaco, type Monaco } from './monaco'
import { useMonacoAriaContainer } from './monaco-accessibility'

export interface CodeViewerProps {
  value: string
  language?: string
  className?: string
  ariaLabel?: string
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

export function CodeViewer({ value, language = 'json', className, ariaLabel }: CodeViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const ariaContainer = useMonacoAriaContainer()
  const theme = useApp((state) => state.theme)
  const [ready, setReady] = useState(false)

  // Latest props, read from the (async) creation effect below so a value/
  // language change that lands mid-load isn't lost to a stale closure.
  const valueRef = useRef(value)
  const languageRef = useRef(language)
  valueRef.current = value
  languageRef.current = language

  const editor = useRef<ReturnType<Monaco['editor']['create']> | null>(null)
  const model = useRef<ReturnType<Monaco['editor']['createModel']> | null>(null)

  // Create the editor once. Later value/language changes update the model
  // in the effect below instead of tearing this down and rebuilding it.
  useEffect(() => {
    if (!ariaContainer) return
    let disposed = false
    loadMonaco().then((monaco) => {
      if (disposed || !containerRef.current || !ariaContainer.isConnected) return
      const textModel = monaco.editor.createModel(valueRef.current, languageRef.current)
      const instance = monaco.editor.create(containerRef.current, {
        ariaContainerElement: ariaContainer,
        model: textModel,
        readOnly: true,
        domReadOnly: true,
        minimap: { enabled: false },
        wordWrap: 'on',
        lineNumbers: 'on',
        folding: true,
        scrollBeyondLastLine: false,
        renderLineHighlight: 'none',
        contextmenu: true,
        fontFamily: cssVar('--font-mono-family'),
        fontSize: Number.parseFloat(cssVar('--text-mono-size')) || 12.5,
        padding: { top: 8, bottom: 8 },
        automaticLayout: true,
        stickyScroll: { enabled: false },
        guides: { indentation: true },
        overviewRulerLanes: 0,
      })
      model.current = textModel
      editor.current = instance
      setReady(true)
    })
    return () => {
      disposed = true
      editor.current?.dispose()
      model.current?.dispose()
      editor.current = null
      model.current = null
    }
    // Value/language updates mutate the model; a new boundary replaces the unlocked UI.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ariaContainer])

  // Keep the model in sync without recreating the editor.
  useEffect(() => {
    const textModel = model.current
    if (!textModel || textModel.isDisposed()) return
    loadMonaco().then((monaco) => {
      if (textModel.isDisposed()) return
      if (textModel.getValue() !== value) textModel.setValue(value)
      if (textModel.getLanguageId() !== language) monaco.editor.setModelLanguage(textModel, language)
    })
  }, [value, language])

  // Theme follows the app. The shell toggles the `dark` class on <html> in
  // its own effect, so watch that class directly (via MutationObserver)
  // rather than racing it, and also listen for the OS preference change
  // that drives 'system' mode.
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
}

export function JsonViewer({ value, className, ariaLabel }: { value: unknown; className?: string; ariaLabel?: string }) {
  return <CodeViewer value={JSON.stringify(value, null, 2)} language='json' className={className} ariaLabel={ariaLabel} />
}
