import { isAbsolute, join, normalize, resolve, sep } from 'node:path'

/** The fixed layout of a weightroom home (docs/design.md §5, adapted to a single home). */
export const LAYOUT = {
  config: 'weightroom.json',
  store: 'store',
  records: 'records',
  cards: 'cards',
  pages: 'pages',
  media: 'media',
  views: 'views',
  transfers: 'transfers',
  inbox: 'inbox',
  cache: 'cache',
  state: 'state',
  index: 'index.sqlite',
} as const

export function recordPath(home: string, id: string): string {
  return join(home, LAYOUT.records, `${id}.json`)
}

export function cardPath(home: string, id: string): string {
  return join(home, LAYOUT.cards, `${id}.md`)
}

export function pagePath(home: string, id: string): string {
  return join(home, LAYOUT.pages, `${id}.json`)
}

export function mediaDir(home: string, id: string): string {
  return join(home, LAYOUT.media, id)
}

export function storeDir(home: string, id: string): string {
  return join(home, LAYOUT.store, id)
}

export function viewDir(home: string, view: string): string {
  return join(home, LAYOUT.views, view)
}

export function transfersDir(home: string): string {
  return join(home, LAYOUT.transfers)
}

/** Where files made on this machine wait to be registered (`inbox/forge/` is the AIStudio forge's); the only place `register` reads from. */
export function inboxDir(home: string): string {
  return join(home, LAYOUT.inbox)
}

export function indexPath(home: string): string {
  return join(home, LAYOUT.index)
}

/** Resolves a home-relative path to an absolute one, rejecting escapes (`..`, absolute input, NUL). */
export function resolvePath(home: string, relative: string): string {
  if (relative.includes('\0')) throw new Error(`invalid path: contains NUL (${relative})`)
  if (isAbsolute(relative)) throw new Error(`invalid path: must be relative to the home (${relative})`)
  const homeAbs = resolve(home)
  const full = normalize(join(homeAbs, relative))
  if (full !== homeAbs && !full.startsWith(homeAbs + sep)) {
    throw new Error(`invalid path: escapes the weightroom home (${relative})`)
  }
  return full
}

/** The inverse of resolvePath: an absolute path under home, as a home-relative posix-ish path. */
export function toRelative(home: string, absolute: string): string {
  const homeAbs = resolve(home)
  const abs = resolve(absolute)
  if (abs !== homeAbs && !abs.startsWith(homeAbs + sep)) {
    throw new Error(`path is not under the home: ${absolute}`)
  }
  return abs === homeAbs ? '' : abs.slice(homeAbs.length + 1)
}
