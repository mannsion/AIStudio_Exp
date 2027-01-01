import { test } from 'bun:test'
import { deepStrictEqual as assertEquals } from 'node:assert/strict'
import { closeTab, keepTab, limitTabs, moveTab, nextTab, openTab, type GroupOf } from '../../src/lib/tabs/model.ts'
import { resolveTabSettings } from '../../src/lib/tabs/settings.ts'
import { TEST_APP_SETTINGS } from '../support/settings.ts'
import type { CenterTab } from '../../src/lib/tabs/types.ts'

const paths = (tabs: CenterTab[]) => tabs.map((tab) => `${tab.preview ? '~' : ''}${tab.path}`)
const DEFAULT_TAB_SETTINGS = TEST_APP_SETTINGS.tabs

test('with previews on, opening replaces the preview tab until it is kept; existing tabs are reused', () => {
  const previews = { ...DEFAULT_TAB_SETTINGS, preview: true }
  let tabs = openTab([], '/images', previews, 1)
  tabs = openTab(tabs, '/images/a', previews, 2)
  assertEquals(paths(tabs), ['~/images/a'])
  tabs = keepTab(tabs, '/images/a')
  tabs = openTab(tabs, '/characters', previews, 3)
  assertEquals(paths(tabs), ['/images/a', '~/characters'])
  tabs = openTab(tabs, '/images/a', previews, 4)
  assertEquals(paths(tabs), ['/images/a', '~/characters'])
  assertEquals(tabs[0]!.usedAt, 4)
})

test('without previews every location gets its own tab; the limit closes the least recently used, never the current', () => {
  const settings = { ...DEFAULT_TAB_SETTINGS, preview: false, limit: 2 }
  let tabs = openTab([], '/a', settings, 1)
  tabs = openTab(tabs, '/b', settings, 2)
  tabs = openTab(tabs, '/c', settings, 3)
  assertEquals(paths(tabs), ['/b', '/c'])
  assertEquals(paths(limitTabs([{ path: '/old', usedAt: 0 }, { path: '/x', usedAt: 5 }], 1, '/old')), ['/old'])
})

test('by default tabs stay open until closed, and earlier preview tabs become kept', () => {
  let tabs = openTab([{ path: '/models', preview: true, usedAt: 1 }], '/images', DEFAULT_TAB_SETTINGS, 2)
  assertEquals(paths(tabs), ['/models', '/images'])
  tabs = openTab(tabs, '/models', DEFAULT_TAB_SETTINGS, 3)
  assertEquals(paths(tabs), ['/models', '/images'])
})

test('closing moves to the most recently used tab still shown', () => {
  const tabs: CenterTab[] = [{ path: '/a', usedAt: 1 }, { path: '/b', usedAt: 3 }, { path: '/hidden', usedAt: 9 }]
  assertEquals(nextTab(closeTab(tabs, '/b'), (tab) => tab.path !== '/hidden', '/b')?.path, '/a')
})

test('a workspace overrides the app tab settings key by key', () => {
  assertEquals(resolveTabSettings({ preview: true, limit: 10 }, { preview: false }), { preview: false, limit: 10 })
  assertEquals(resolveTabSettings(DEFAULT_TAB_SETTINGS, undefined), DEFAULT_TAB_SETTINGS)
})

const byFeature: GroupOf = (path) => path.split('/')[1] ?? ''

test('each group has its own preview tab, and a new tab goes after the last tab of its group', () => {
  const previews = { ...DEFAULT_TAB_SETTINGS, preview: true }
  let tabs = openTab([], '/images/a', previews, 1, byFeature)
  tabs = openTab(tabs, '/characters/x', previews, 2, byFeature)
  assertEquals(paths(tabs), ['~/images/a', '~/characters/x'], 'another group keeps the first preview')
  tabs = openTab(tabs, '/images/b', previews, 3, byFeature)
  assertEquals(paths(tabs), ['~/images/b', '~/characters/x'], 'the same group replaces its own preview')
  tabs = keepTab(tabs, '/images/b')
  tabs = openTab(tabs, '/images/c', previews, 4, byFeature)
  assertEquals(paths(tabs), ['/images/b', '~/images/c', '~/characters/x'], 'inserted inside its group, not at the end')
})

test('tabs move by drag and drop', () => {
  const tabs: CenterTab[] = [{ path: '/images/a', usedAt: 1 }, { path: '/characters/x', usedAt: 2 }, { path: '/images/b', usedAt: 3 }]
  assertEquals(paths(moveTab(tabs, '/images/b', '/images/a')), ['/images/b', '/images/a', '/characters/x'])
  assertEquals(paths(moveTab(tabs, '/images/a', null)), ['/characters/x', '/images/b', '/images/a'])
  assertEquals(moveTab(tabs, '/missing', null), tabs)
})
