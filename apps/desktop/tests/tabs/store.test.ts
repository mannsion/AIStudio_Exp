import { test } from 'bun:test'
import { closeCenterTab, keepCenterTab, loadTabs, resetTabs, tabStore, visitTab } from '../../src/store/tab-store.ts'

function assert(value: unknown) { if (!value) throw new Error('Tab ownership regression') }
const settings = { preview: true, limit: 20 }

test('plugin keep requests survive navigation before the center tab mounts', () => {
  resetTabs()
  keepCenterTab('/characters/heroes/fixture')
  visitTab('/characters/heroes/fixture', settings)
  visitTab('/images/fixture', settings)
  assert(tabStore.state.tabs.length === 2 && !tabStore.state.tabs[0].preview)
  resetTabs()
})

test('pending kept tabs cannot escape a workspace change or an explicit close', () => {
  keepCenterTab('/characters')
  loadTabs('different-workspace', [])
  visitTab('/characters', settings)
  assert(tabStore.state.tabs[0].preview)
  keepCenterTab('/images')
  closeCenterTab('/images')
  visitTab('/images', settings)
  assert(tabStore.state.tabs[0].path === '/images' && tabStore.state.tabs[0].preview)
  resetTabs()
})
