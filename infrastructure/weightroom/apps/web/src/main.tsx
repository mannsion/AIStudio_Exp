import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { createClient, type WeightroomClient } from '@weightroom/client'
import { App } from './app.tsx'
import { applyTheme, readTheme } from './theme.ts'
import './app.css'

applyTheme(readTheme())

async function createAppClient(): Promise<WeightroomClient> {
  if (import.meta.env.VITE_WEIGHTROOM_MOCK === '1') {
    const { createMockClient } = await import('@weightroom/client/mock')
    return createMockClient()
  }
  // Relative (`''`): every request this client makes is a root-relative-free path
  // (`'api/health'`, never `'/api/health'`), resolved by the browser against this
  // page's own location — correct whether the page is served at `/` or behind a
  // reverse-proxy path prefix that's stripped before reaching the server (e.g. an
  // iframe at `/weightroom/`). The dev server proxies `/api` and `/auth` (vite.config.ts).
  return createClient({ baseUrl: '' })
}

const client = await createAppClient()

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App client={client} />
  </StrictMode>,
)
