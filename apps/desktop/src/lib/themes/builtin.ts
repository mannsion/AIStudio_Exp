import { registerTheme } from './registry'
import type { ThemeColors, ThemePreset } from './types'

/** A dark preset from its palette's tones: page, panel, raised, hover, border, field, text, dim text, accent, text on accent, sidebar, selection, selection text, danger. */
const dark = (id: string, label: string, [background, card, popover, accent, border, input, foreground, mutedForeground, primary, primaryForeground, sidebar, sidebarAccent, sidebarAccentForeground, destructive]: string[]): ThemePreset => {
  const colors: ThemeColors = { background, card, popover, secondary: accent, muted: popover, accent, border, input, foreground, mutedForeground, primary, primaryForeground, sidebar, sidebarAccent, sidebarAccentForeground, destructive }
  return { id, label, mode: 'dark', colors, swatch: [background, border, primary] }
}

/** A light preset from the same tones. */
const light = (id: string, label: string, tones: string[]): ThemePreset => {
  const preset = dark(id, label, tones)
  // on a light page the quiet fills sit a step below the page, not above it
  return { ...preset, mode: 'light', colors: { ...preset.colors!, muted: tones[3]!, secondary: tones[3]! } }
}

export const BUILTIN_THEMES: readonly ThemePreset[] = [
  { id: 'slate-light', label: 'Slate', mode: 'light', colors: null, swatch: ['#f9f9fb', '#e0e1e6', '#3e63dd'] },
  light('sand-light', 'Sand', ['#f9f9f8', '#fdfdfc', '#ffffff', '#e9e8e6', '#e2e1de', '#dad9d6', '#21201c', '#63635e', '#12a594', '#ffffff', '#f1f0ef', '#e0f8f3', '#008573', '#dc3e42']),
  light('mauve-light', 'Mauve', ['#faf9fb', '#fdfcfd', '#ffffff', '#eae7ec', '#e3dfe6', '#dbd8e0', '#211f26', '#65636d', '#6e56cf', '#ffffff', '#f2eff3', '#f4f0fe', '#6550b9', '#dc3e42']),
  light('olive-light', 'Olive', ['#f8faf8', '#fcfdfc', '#ffffff', '#e7e9e7', '#dfe2df', '#d7dad7', '#1d211c', '#60655f', '#46a758', '#ffffff', '#eff1ef', '#e9f6e9', '#2a7e3b', '#dc3e42']),
  light('github-light', 'GitHub Light', ['#ffffff', '#f6f8fa', '#ffffff', '#eaeef2', '#d0d7de', '#d0d7de', '#1f2328', '#59636e', '#0969da', '#ffffff', '#f6f8fa', '#ddf4ff', '#0969da', '#cf222e']),
  light('geist-light', 'Geist', ['#ffffff', '#fafafa', '#ffffff', '#f2f2f2', '#ebebeb', '#d8d8d8', '#171717', '#666666', '#0070f3', '#ffffff', '#fafafa', '#e9f4ff', '#0068d6', '#e5484d']),
  light('nord-light', 'Nord Snow Storm', ['#eceff4', '#e5e9f0', '#f2f4f8', '#d8dee9', '#d8dee9', '#c8d0dc', '#2e3440', '#4c566a', '#5e81ac', '#ffffff', '#e5e9f0', '#d3dfee', '#2e3440', '#bf616a']),
  light('latte', 'Catppuccin Latte', ['#eff1f5', '#e6e9ef', '#f5f6f9', '#dce0e8', '#ccd0da', '#bcc0cc', '#4c4f69', '#6c6f85', '#8839ef', '#ffffff', '#e6e9ef', '#e3d7fb', '#5d1fb5', '#d20f39']),
  light('rose-pine-dawn', 'Rosé Pine Dawn', ['#faf4ed', '#fffaf3', '#fffaf3', '#f2e9e1', '#dfdad9', '#cecacd', '#575279', '#797593', '#907aa9', '#ffffff', '#f4ede8', '#ece4f1', '#575279', '#b4637a']),
  light('solarized-light', 'Solarized Light', ['#fdf6e3', '#f7f0dc', '#fdf6e3', '#eee8d5', '#e4dcc4', '#d9d1b8', '#586e75', '#839496', '#268bd2', '#ffffff', '#eee8d5', '#dde6e9', '#073642', '#dc322f']),
  light('one-light', 'One Light', ['#fafafa', '#f0f0f1', '#ffffff', '#e5e5e6', '#dbdbdc', '#d0d0d1', '#383a42', '#696c77', '#4078f2', '#ffffff', '#f0f0f1', '#dde7fd', '#2b5bc9', '#e45649']),
  light('tokyo-day', 'Tokyo Night Day', ['#e1e2e7', '#d5d6db', '#e9e9ed', '#c4c8da', '#c4c8da', '#b4b8cc', '#3760bf', '#6172b0', '#2e7de9', '#ffffff', '#d5d6db', '#c8d3f5', '#2e3c64', '#f52a65']),
  { id: 'slate-dark', label: 'Slate', mode: 'dark', colors: null, swatch: ['#111113', '#2e3135', '#5472e4'] },
  dark('classic', 'Classic', ['#0b0b0d', '#121215', '#17171b', '#222228', '#26262c', '#303037', '#ededef', '#a3a3ad', '#4c8dff', '#ffffff', '#0f0f12', '#1a2438', '#f5f5f7', '#f2555a']),
  dark('mauve', 'Mauve', ['#121113', '#1a191b', '#232225', '#323035', '#323035', '#3c393f', '#eeeef0', '#b5b2bc', '#6e56cf', '#ffffff', '#161518', '#2c2250', '#d9ccff', '#ec5d5e']),
  dark('sand', 'Sand', ['#111110', '#191918', '#222221', '#31312e', '#31312e', '#3b3a37', '#eeeeec', '#b5b3ad', '#12a594', '#ffffff', '#151514', '#0d2d2a', '#adf0dd', '#ec5d5e']),
  dark('olive', 'Olive', ['#111210', '#181917', '#212220', '#2f312e', '#2f312e', '#383a36', '#eceeec', '#afb5ad', '#46a758', '#ffffff', '#141513', '#1b2a1e', '#c2f0c2', '#ec5d5e']),
  dark('github-dimmed', 'GitHub Dark Dimmed', ['#22272e', '#2d333b', '#2d333b', '#373e47', '#444c56', '#545d68', '#adbac7', '#768390', '#539bf5', '#ffffff', '#1c2128', '#253a5c', '#cdd9e5', '#e5534b']),
  dark('geist', 'Geist', ['#0a0a0a', '#111111', '#171717', '#1f1f1f', '#2e2e2e', '#363636', '#ededed', '#a1a1a1', '#3291ff', '#ffffff', '#0f0f0f', '#10233d', '#cfe3ff', '#ff6166']),
  dark('nord', 'Nord', ['#2e3440', '#3b4252', '#434c5e', '#434c5e', '#4c566a', '#4c566a', '#eceff4', '#a3acbc', '#88c0d0', '#2e3440', '#2a2f3a', '#3b4a5c', '#e5f2f5', '#bf616a']),
  dark('mocha', 'Catppuccin Mocha', ['#1e1e2e', '#181825', '#313244', '#313244', '#45475a', '#45475a', '#cdd6f4', '#a6adc8', '#cba6f7', '#1e1e2e', '#181825', '#3b3354', '#e6dcfd', '#f38ba8']),
  dark('frappe', 'Catppuccin Frappé', ['#303446', '#292c3c', '#414559', '#414559', '#51576d', '#51576d', '#c6d0f5', '#a5adce', '#8caaee', '#232634', '#292c3c', '#3c4a6c', '#dbe4fb', '#e78284']),
  dark('tokyo-night', 'Tokyo Night', ['#1a1b26', '#1f2335', '#24283b', '#292e42', '#292e42', '#3b4261', '#c0caf5', '#9aa5ce', '#7aa2f7', '#1a1b26', '#16161e', '#283457', '#dbe3ff', '#f7768e']),
  dark('rose-pine', 'Rosé Pine', ['#191724', '#1f1d2e', '#26233a', '#2a2740', '#403d52', '#403d52', '#e0def4', '#908caa', '#c4a7e7', '#191724', '#16141f', '#312a46', '#ebe2f9', '#eb6f92']),
  dark('one-dark', 'One Dark', ['#282c34', '#2c313a', '#2f343f', '#3a3f4b', '#3e4451', '#4b5263', '#abb2bf', '#7f848e', '#61afef', '#282c34', '#21252b', '#2f3d52', '#d7e7f9', '#e06c75']),
]

for (const preset of BUILTIN_THEMES) registerTheme(preset)
