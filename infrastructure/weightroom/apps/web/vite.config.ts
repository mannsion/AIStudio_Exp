import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

const packages = (name: string) => fileURLToPath(new URL(`../../packages/${name}`, import.meta.url))

export default defineConfig({
  // relative asset URLs: this build is served from an arbitrary path prefix (a reverse
  // proxy strips it before forwarding to the server, e.g. `/weightroom/` in an iframe),
  // so absolute `/assets/...` references would 404 one level up.
  base: './',
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: [
      // more specific subpaths first — see note in AGENTS report on alias ordering
      { find: '@weightroom/ui/connected', replacement: packages('ui/connected.ts') },
      { find: '@weightroom/ui', replacement: packages('ui/mod.ts') },
      { find: '@weightroom/client/mock', replacement: packages('client/src/mock.ts') },
      { find: '@weightroom/client', replacement: packages('client/mod.ts') },
      { find: '@weightroom/react', replacement: packages('react/mod.ts') },
      { find: '@weightroom/core', replacement: packages('core/mod.ts') },
    ],
  },
  server: {
    host: '127.0.0.1',
    proxy: {
      '/api': { target: 'http://127.0.0.1:8793', changeOrigin: true },
      '/auth': { target: 'http://127.0.0.1:8793', changeOrigin: true },
    },
  },
  build: {
    outDir: 'dist',
  },
})
