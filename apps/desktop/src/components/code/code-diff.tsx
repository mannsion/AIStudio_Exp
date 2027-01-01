/**
 * Read-only diff of two texts (Monaco's diff editor): "compare with default"
 * for an agent doc. Sibling of code-viewer.tsx and code-editor.tsx: shares
 * their lazy loader and app theme.
 */
import { useEffect, useRef, useState } from 'react'
import { isDark } from '~/lib/theme'
import { cn } from '~/lib/utils'
import { useApp } from '~/store/app-store'
import { applyMonacoTheme, loadMonaco, type Monaco } from './monaco'
import { useMonacoAriaContainer } from './monaco-accessibility'
import { LoadingLine } from '~/components/ui/empty-state'

// Monaco forwards standalone editor options to both diff panes, including this public ARIA option.
type DiffOptions = NonNullable<Parameters<Monaco['editor']['createDiffEditor']>[1]>
  & Pick<NonNullable<Parameters<Monaco['editor']['create']>[1]>, 'ariaContainerElement'>

export interface CodeDiffProps {
  original: string
  modified: string
  language?: string
  /** Stacked (original above modified) instead of side by side. */
  inline?: boolean
  ariaLabel?: string
  className?: string
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

export function CodeDiff({ original, modified, language = 'markdown', inline = false, ariaLabel, className }: CodeDiffProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const ariaContainer = useMonacoAriaContainer()
  const theme = useApp((state) => state.theme)
  const [ready, setReady] = useState(false)

  const originalRef = useRef(original)
  const modifiedRef = useRef(modified)
  const languageRef = useRef(language)
  originalRef.current = original
  modifiedRef.current = modified
  languageRef.current = language

  const diffEditor = useRef<ReturnType<Monaco['editor']['createDiffEditor']> | null>(null)
  const originalModel = useRef<ReturnType<Monaco['editor']['createModel']> | null>(null)
  const modifiedModel = useRef<ReturnType<Monaco['editor']['createModel']> | null>(null)

  // Create the diff editor once; later prop changes update the two models or
  // the layout option below instead of recreating it.
  useEffect(() => {
    if (!ariaContainer) return
    let disposed = false
    loadMonaco().then((monaco) => {
      if (disposed || !containerRef.current || !ariaContainer.isConnected) return
      const originalTextModel = monaco.editor.createModel(originalRef.current, languageRef.current)
      const modifiedTextModel = monaco.editor.createModel(modifiedRef.current, languageRef.current)
      const options: DiffOptions = {
        ariaContainerElement: ariaContainer,
        readOnly: true,
        renderSideBySide: !inline,
        minimap: { enabled: false },
        wordWrap: 'on',
        scrollBeyondLastLine: false,
        renderOverviewRuler: false,
        automaticLayout: true,
        fontFamily: cssVar('--font-mono-family'),
        fontSize: Number.parseFloat(cssVar('--text-mono-size')) || 12.5,
      }
      const instance = monaco.editor.createDiffEditor(containerRef.current, options)
      instance.setModel({ original: originalTextModel, modified: modifiedTextModel })
      originalModel.current = originalTextModel
      modifiedModel.current = modifiedTextModel
      diffEditor.current = instance
      setReady(true)
    })
    return () => {
      disposed = true
      diffEditor.current?.dispose()
      originalModel.current?.dispose()
      modifiedModel.current?.dispose()
      diffEditor.current = null
      originalModel.current = null
      modifiedModel.current = null
    }
    // A new accessibility boundary means the unlocked UI was replaced.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ariaContainer])

  useEffect(() => {
    diffEditor.current?.updateOptions({ renderSideBySide: !inline })
  }, [inline])

  useEffect(() => {
    const originalTextModel = originalModel.current
    const modifiedTextModel = modifiedModel.current
    if (!originalTextModel || !modifiedTextModel || originalTextModel.isDisposed() || modifiedTextModel.isDisposed()) return
    loadMonaco().then((monaco) => {
      if (originalTextModel.isDisposed() || modifiedTextModel.isDisposed()) return
      if (originalTextModel.getValue() !== original) originalTextModel.setValue(original)
      if (modifiedTextModel.getValue() !== modified) modifiedTextModel.setValue(modified)
      if (originalTextModel.getLanguageId() !== language) monaco.editor.setModelLanguage(originalTextModel, language)
      if (modifiedTextModel.getLanguageId() !== language) monaco.editor.setModelLanguage(modifiedTextModel, language)
    })
  }, [original, modified, language])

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

  return (
    <div className={cn('relative h-full min-h-0 w-full', className)} aria-label={ariaLabel}>
      {!ready ? <LoadingLine what="the diff" className="absolute inset-0 overflow-auto p-2 text-small" /> : null}
      <div ref={containerRef} className={cn('absolute inset-0', !ready && 'hidden')} />
    </div>
  )
}
