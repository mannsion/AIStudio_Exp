/// <reference types="vite/client" />
/**
 * Lazy, fully offline Monaco loader.
 *
 * The desktop app has no network dependency for its editor chrome: the
 * editor core, the JSON language service, and their web workers are all
 * bundled by Vite straight out of the local `monaco-editor` package (this
 * is why we don't use `@monaco-editor/react`, which fetches Monaco from a
 * CDN at runtime). Editor features load before the standalone service
 * container initializes. Only the JSON language service and Markdown
 * tokenizer are registered; the other bundled languages stay unloaded.
 *
 * Everything here touches `window`/`self` on load, so only import this
 * module from client code (e.g. inside a `useEffect`), never at the top
 * level of a module that also runs during SSR.
 */

import EditorWorker from 'monaco-editor/editor/editor.worker.js?worker'
import JsonWorker from 'monaco-editor/language/json/json.worker.js?worker'

export type Monaco = typeof import('monaco-editor/editor/editor.api.js')
type ThemeData = Parameters<Monaco['editor']['defineTheme']>[1]

let monacoPromise: Promise<Monaco> | null = null

/**
 * Memoized so viewers, source editors, diff editors, and theme updates all
 * wait for the same feature registrations before touching Monaco services.
 */
export function loadMonaco(): Promise<Monaco> {
  if (!monacoPromise) {
    monacoPromise = (async () => {
      globalThis.MonacoEnvironment = {
        getWorker: (_workerId: string, label: string) =>
          label === 'json' ? new JsonWorker() : new EditorWorker(),
      }
      // Monaco 0.57's lazy JSON worker manager also imports editor features.
      // Register them first: StandaloneServices captures singleton services
      // on its first theme/model/editor access, before JSON mode loads.
      await import('monaco-editor/features/register.all.js')
      const [monaco] = await Promise.all([
        import('monaco-editor/editor/editor.api.js'),
        import('monaco-editor/languages/features/json/register.js'),
        import('monaco-editor/languages/definitions/markdown/register.js'),
      ])
      return monaco
    })()
  }
  return monacoPromise
}

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim()
}

function withAlpha(hex: string, alpha: string) {
  return /^#[0-9a-f]{6}$/i.test(hex) ? `${hex}${alpha}` : hex
}

function themeData(dark: boolean): ThemeData {
  const muted = cssVar('--muted-foreground')
  return {
    base: dark ? 'vs-dark' : 'vs',
    inherit: true,
    rules: [],
    colors: {
      'editor.background': cssVar('--card'),
      'editor.foreground': cssVar('--foreground'),
      'editorLineNumber.foreground': muted,
      'editorLineNumber.activeForeground': cssVar('--foreground'),
      'editor.selectionBackground': cssVar('--accent'),
      'editor.lineHighlightBackground': withAlpha(cssVar('--accent'), '14'),
      'scrollbarSlider.background': withAlpha(muted, '1a'),
      'scrollbarSlider.hoverBackground': withAlpha(muted, '2a'),
      'scrollbarSlider.activeBackground': withAlpha(muted, '33'),
      'editorWidget.background': cssVar('--card'),
      'editorWidget.border': cssVar('--border'),
    },
  }
}

/**
 * (Re)defines `aistudio-dark`/`aistudio-light` from the CSS variables that are
 * active right now, then switches to the one matching `dark`. Light and
 * dark read different variable values, so callers re-run this on every
 * theme change rather than defining the themes once.
 */
export async function applyMonacoTheme(dark: boolean) {
  const monaco = await loadMonaco()
  const name = dark ? 'aistudio-dark' : 'aistudio-light'
  monaco.editor.defineTheme(name, themeData(dark))
  monaco.editor.setTheme(name)
}
