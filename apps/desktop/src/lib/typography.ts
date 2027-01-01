export type WorkspaceTypography = {
  sans?: string
  serif?: string
  mono?: string
  baseSize?: number
  headingSize?: number
  uiSize?: number
  monoSize?: number
  smallSize?: number
}

export function applyTypography(typography?: WorkspaceTypography) {
  const root = document.documentElement.style
  const set = (name: string, value?: string) => {
    if (value) root.setProperty(name, value)
    else root.removeProperty(name)
  }

  set('--font-sans-family', typography?.sans)
  set('--font-serif-family', typography?.serif)
  set('--font-mono-family', typography?.mono)
  set('--text-base-size', px(typography?.baseSize))
  set('--text-heading-size', px(typography?.headingSize))
  set('--text-ui-size', px(typography?.uiSize))
  set('--text-mono-size', px(typography?.monoSize))
  set('--text-small-size', px(typography?.smallSize))
}

function px(value?: number) {
  return typeof value === 'number' ? `${value}px` : undefined
}
