import { tanstackStart } from '@tanstack/react-start/plugin/vite'
import { defineConfig } from 'vite'
import viteReact from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { nitro } from 'nitro/vite'
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import bootstrap from '../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import application from './package.json' with { type: 'json' }
import { developmentGateway, developmentServerOptions, lanHostsFromEnv } from './src/desktop/dev-gateway'

const APP_PORT = Number(process.env.AISTUDIO_APP_PORT) || bootstrap.app.port
const gateway = process.env.AISTUDIO_GATEWAY_URL || `http://${bootstrap.gateway.publicHost}:${process.env.AISTUDIO_PORT || bootstrap.gateway.port}`
const bind = process.env.AISTUDIO_DEV_BIND_HOST || '127.0.0.1'
// the LAN host names the gateway's machine-local settings name (other computers reach the dev server through the gateway)
const gatewayEnv = fileURLToPath(new URL('../../infrastructure/configuration/services/traefik/local.env', import.meta.url))
const lanHosts = existsSync(gatewayEnv) ? lanHostsFromEnv(readFileSync(gatewayEnv, 'utf8')) : []

const weightroomPackage = (name: string) => fileURLToPath(new URL(`../../infrastructure/weightroom/packages/${name}`, import.meta.url))

export default defineConfig({
  // One id per build or dev-server start, shared by browser and server code (src/lib/build.ts).
  define: { __AISTUDIO_BUILD__: JSON.stringify(crypto.randomUUID()) },
  server: developmentServerOptions(bind, gateway, APP_PORT, bootstrap.gateway.host, lanHosts),
  resolve: {
    tsconfigPaths: true,
    alias: [
      { find: '@weightroom/ui/connected', replacement: weightroomPackage('ui/connected.ts') },
      { find: '@weightroom/ui', replacement: weightroomPackage('ui/mod.ts') },
      { find: '@weightroom/client', replacement: weightroomPackage('client/mod.ts') },
      { find: '@weightroom/react', replacement: weightroomPackage('react/mod.ts') },
      { find: '@weightroom/core', replacement: weightroomPackage('core/mod.ts') },
    ],
    // Reused library source consumes the app's declared peers in dev and clean release builds.
    dedupe: Object.keys(application.dependencies),
  },
  // Monaco loads on demand (components/code); bundling it at startup avoids a dev reload the first time it opens.
  optimizeDeps: {
    include: [
      'monaco-editor/editor/editor.api.js',
      'monaco-editor/features/register.all.js',
      'monaco-editor/languages/features/json/register.js',
      'monaco-editor/languages/definitions/markdown/register.js',
    ],
  },
  plugins: [
    tailwindcss(),
    tanstackStart({
      srcDirectory: 'src',
    }),
    viteReact(),
    nitro({ preset: 'bun' }),
    developmentGateway({ directory: process.env.AISTUDIO_DEV_ROUTE_DIRECTORY || fileURLToPath(new URL('../../infrastructure/configuration/services/traefik/dynamic/', import.meta.url)), port: APP_PORT, gateway, bind, owner: process.env.AISTUDIO_DEV_SESSION || crypto.randomUUID(), project: process.env.AISTUDIO_DEV_PROJECT || bootstrap.docker.project, gatewayService: bootstrap.gateway.host, outputBytes: bootstrap.limits.healthResponseBytes, ...bootstrap.timings }),
  ],
})
