/** One color theme: what it is called, which mode it belongs to, and its colors (null: the base theme in styles/app.css). */
export type ThemeColors = {
  background: string; foreground: string; card: string; popover: string; primary: string; primaryForeground: string
  secondary: string; muted: string; mutedForeground: string; accent: string; destructive: string; border: string; input: string
  sidebar: string; sidebarAccent: string; sidebarAccentForeground: string
}
export type ThemePreset = { id: string; label: string; mode: 'light' | 'dark'; colors: ThemeColors | null; swatch: [string, string, string] }
