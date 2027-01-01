import * as DropdownMenu from '@radix-ui/react-dropdown-menu'
import { Check, ChevronDown } from 'lucide-react'
import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { Tip } from '~/components/ui/tooltip'
import { applyThemeColors, DEFAULT_THEME_CHOICE, parseThemeChoice, subscribeThemes, THEME_CHOICE_KEY, type ThemeChoice, type ThemePreset, themeOf, themes } from '~/lib/themes'
import { cn } from '~/lib/utils'
import { appStore, setTheme, useApp, useRememberedJson } from '~/store/app-store'

/** The preset chosen for each mode (remembered). */
export function useThemeChoice(): [ThemeChoice, (next: ThemeChoice) => void] {
  return useRememberedJson<ThemeChoice>(THEME_CHOICE_KEY, DEFAULT_THEME_CHOICE, parseThemeChoice)
}
const useThemes = () => useSyncExternalStore(subscribeThemes, themes, themes)

/** Whether the app shows dark now (the system's choice included). */
function useDarkNow(): boolean {
  const mode = useApp((state) => state.theme)
  const systemDark = useSyncExternalStore(
    (listener) => { const media = window.matchMedia('(prefers-color-scheme: dark)'); media.addEventListener('change', listener); return () => media.removeEventListener('change', listener) },
    () => window.matchMedia('(prefers-color-scheme: dark)').matches,
    () => true,
  )
  return mode === 'dark' || (mode === 'system' && systemDark)
}

/** Applies the chosen preset of the mode shown now; mounted once in the app shell. */
export function ThemeApplier() {
  const [choice] = useThemeChoice()
  const dark = useDarkNow()
  useThemes()
  useEffect(() => { applyThemeColors(themeOf(dark ? choice.dark : choice.light)) }, [dark, choice])
  return null
}

function Swatch({ preset }: { preset: ThemePreset }) {
  return <span aria-hidden className="flex h-4 w-7 shrink-0 overflow-hidden rounded-sm ring-1 ring-black/15">
    {preset.swatch.map((color, index) => <span key={index} className="flex-1" style={{ background: color }} />)}
  </span>
}

/** The list of one mode's presets, as menu items or as buttons. */
function Choices({ mode, menu }: { mode: 'light' | 'dark'; menu: boolean }) {
  const [choice, setChoice] = useThemeChoice()
  // moving through the menu switches to each theme as it is reached (light or dark); closing without a pick puts the earlier one back
  const preview = (preset: ThemePreset) => {
    if (!menu) return
    if (appStore.state.theme !== preset.mode) setTheme(preset.mode)
    requestAnimationFrame(() => applyThemeColors(preset))
  }
  const all = useThemes().filter((preset) => preset.mode === mode)
  const pick = (id: string) => { setChoice({ ...choice, [mode]: id }); setTheme(mode) }
  return <>{all.map((preset) => {
    const on = choice[mode] === preset.id
    const body = <><Swatch preset={preset} /><span className="flex-1 truncate">{preset.label}</span>{on ? <Check className="size-3.5 text-primary" /> : null}</>
    return menu
      ? <DropdownMenu.Item key={preset.id} data-theme-id={preset.id} onSelect={() => pick(preset.id)} onFocus={() => preview(preset)}
          className="flex cursor-default items-center gap-2 rounded px-2 py-1.5 text-ui outline-none select-none data-highlighted:bg-primary/20 data-highlighted:ring-1 data-highlighted:ring-primary/60">{body}</DropdownMenu.Item>
      : <button key={preset.id} type="button" onClick={() => pick(preset.id)} aria-pressed={on}
          className={cn('flex w-56 items-center gap-2 rounded-md border px-2.5 py-1.5 text-left text-ui transition-colors', on ? 'border-primary/60 bg-accent' : 'border-border hover:bg-accent/60')}>{body}</button>
  })}</>
}

/** The top bar's menu beside the light/dark toggle: the theme each mode uses. */
export function ThemeMenu() {
  const [choice] = useThemeChoice()
  const before = useRef<{ mode: typeof appStore.state.theme; choice: ThemeChoice } | null>(null)
  const latest = useRef(choice)
  latest.current = choice
  const darkNow = useDarkNow()
  const [tab, setTab] = useState<'light' | 'dark'>(darkNow ? 'dark' : 'light')
  const pointed = useRef(false)
  const content = useRef<HTMLDivElement>(null)
  // ←/→ land on the switched-to mode's chosen theme, which then shows
  const switchTab = (next: 'light' | 'dark') => {
    setTab(next)
    requestAnimationFrame(() => content.current?.querySelector<HTMLElement>(`[data-theme-id="${CSS.escape(latest.current[next])}"]`)?.focus())
  }
  const onOpenChange = (open: boolean) => {
    if (open) { setTab(darkNow ? 'dark' : 'light'); before.current = { mode: appStore.state.theme, choice: latest.current }; return }
    const was = before.current
    before.current = null
    // a pick changed the choice: keep what it set; else go back to the mode and theme from before the menu opened
    requestAnimationFrame(() => {
      if (!was || latest.current.light !== was.choice.light || latest.current.dark !== was.choice.dark) return
      setTheme(was.mode)
      const dark = was.mode === 'dark' || (was.mode === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
      applyThemeColors(themeOf(dark ? was.choice.dark : was.choice.light))
    })
  }
  return <DropdownMenu.Root onOpenChange={onOpenChange}>
    <Tip label="Themes">
      <DropdownMenu.Trigger asChild>
        <button type="button" aria-label="Themes" className="grid h-7 w-4 place-items-center rounded text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50">
          <ChevronDown className="size-3.5" />
        </button>
      </DropdownMenu.Trigger>
    </Tip>
    <DropdownMenu.Portal>
      <DropdownMenu.Content ref={content} align="end" sideOffset={6} className="z-50 max-h-[80vh] w-64 overflow-y-auto rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-lg"
        onKeyDown={(event) => { if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); switchTab(event.key === 'ArrowLeft' ? 'light' : 'dark') } }}>
        {/* one menu item, so ↑/↓ reach it like the themes: ←/→ on it (or anywhere in the menu) switch the tab, ↓ goes into the list */}
        <DropdownMenu.Item onSelect={(event) => { event.preventDefault(); if (pointed.current) { pointed.current = false; return } setTab(tab === 'light' ? 'dark' : 'light') }} aria-label={`Mode: ${tab === 'light' ? 'Light' : 'Dark'} (Enter or ← → to switch)`}
          className="mb-1 grid grid-cols-2 gap-0.5 rounded-md bg-muted p-0.5 outline-none data-highlighted:ring-1 data-highlighted:ring-primary/60">
          {(['light', 'dark'] as const).map((mode) => <span key={mode} role="tab" aria-selected={tab === mode} onPointerDown={(event) => { event.preventDefault(); pointed.current = true; setTab(mode) }}
            className={cn('cursor-default rounded px-2 py-1 text-center text-[12px] font-medium transition-colors', tab === mode ? 'bg-background text-foreground shadow-sm' : 'text-muted-foreground hover:text-foreground')}>
            {mode === 'light' ? 'Light' : 'Dark'}
          </span>)}
        </DropdownMenu.Item>
        <Choices key={tab} mode={tab} menu />
      </DropdownMenu.Content>
    </DropdownMenu.Portal>
  </DropdownMenu.Root>
}

/** The same choices as buttons, for Settings › Appearance. */
export function ThemeOptions({ mode }: { mode: 'light' | 'dark' }) {
  return <div className="flex flex-wrap gap-1.5"><Choices mode={mode} menu={false} /></div>
}
