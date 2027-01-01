import type { PluginManifest } from './contracts'

export const pluginSetupHref = (id: string) => `/settings/plugins?plugin=${encodeURIComponent(id)}`

/** Client modules claim only their manifest namespace; specific routes precede parameter fallbacks. */
export function validatePluginClientRoutes(manifests: readonly PluginManifest[], modules: readonly { id: string; routes?: readonly { path: string }[] }[]): void {
  const registered = new Set<string>()
  for (const module of modules) {
    const manifest = manifests.find((manifest) => manifest.id === module.id)
    if (!manifest || registered.has(module.id)) throw new Error(`Unknown or duplicate plugin client module: ${module.id}.`)
    registered.add(module.id)
    const previous: { path: string; segments: string[] }[] = []
    for (const route of module.routes ?? []) {
      if (route.path !== manifest.basePath && !route.path.startsWith(`${manifest.basePath}/`)) throw new Error(`Plugin ${module.id} does not own route ${route.path}.`)
      const segments = route.path.slice(1).split('/')
      const parameters = new Set<string>()
      for (const segment of segments) {
        if (segment.startsWith('$')) {
          const name = segment.slice(1)
          if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(name) || parameters.has(name)) throw new Error(`Invalid or duplicate route parameter: ${route.path}.`)
          parameters.add(name)
        } else if (!/^[a-zA-Z0-9][a-zA-Z0-9_-]*$/.test(segment)) throw new Error(`Invalid plugin route pattern: ${route.path}.`)
      }
      for (const prior of previous) {
        if (prior.segments.length !== segments.length || prior.segments.some((segment, index) => !segment.startsWith('$') && !segments[index].startsWith('$') && segment !== segments[index])) continue
        const priorMoreSpecific = prior.segments.every((segment, index) => segments[index].startsWith('$') || segment === segments[index])
        const currentMoreSpecific = segments.every((segment, index) => prior.segments[index].startsWith('$') || segment === prior.segments[index])
        if (priorMoreSpecific && !currentMoreSpecific) continue
        if (currentMoreSpecific && !priorMoreSpecific) throw new Error(`Plugin route ${route.path} is shadowed by ${prior.path}; declare the specific route first.`)
        throw new Error(`Duplicate or ambiguous plugin routes: ${prior.path} and ${route.path}.`)
      }
      previous.push({ path: route.path, segments })
    }
  }
  for (const manifest of manifests) if (!registered.has(manifest.id)) throw new Error(`Missing plugin client module: ${manifest.id}.`)
}

/**
 * Where an old route moved (a manifest's `legacyRoutes`): the new path with the old one's parameters and its query, or null when
 * the path is a route of its own today (`routes`) or no legacy route matches it.
 */
export function movedRoute(manifests: readonly PluginManifest[], routes: readonly string[], href: string): string | null {
  const cut = href.search(/[?#]/)
  const pathname = cut < 0 ? href : href.slice(0, cut)
  const rest = cut < 0 ? '' : href.slice(cut)
  if (routes.some((route) => matchPluginRoute(route, pathname))) return null
  for (const manifest of manifests) for (const legacy of manifest.legacyRoutes ?? []) {
    const params = matchPluginRoute(legacy.from, pathname)
    if (params) return legacy.to.split('/').map((segment) => segment.startsWith('$') ? encodeURIComponent(params[segment.slice(1)] ?? '') : segment).join('/') + rest
  }
  return null
}

/** Installed route patterns use named path segments; no feature-specific route union is required. */
export function matchPluginRoute(pattern: string, pathname: string): Record<string, string> | null {
  const expected = pattern.replace(/\/$/, '').split('/')
  const actual = pathname.replace(/\/$/, '').split('/')
  if (expected.length !== actual.length) return null
  const params: Record<string, string> = {}
  for (let index = 0; index < expected.length; index++) {
    if (!expected[index].startsWith('$')) { if (expected[index] !== actual[index]) return null; continue }
    try {
      const value = decodeURIComponent(actual[index])
      if (!value || value === '.' || value === '..' || /[\/\\\u0000-\u001f\u007f]/.test(value)) return null
      params[expected[index].slice(1)] = value
    } catch { return null }
  }
  return params
}
