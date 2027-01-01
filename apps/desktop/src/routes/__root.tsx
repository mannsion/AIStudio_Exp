/// <reference types="vite/client" />
import type { QueryClient } from '@tanstack/react-query'
import {
  createRootRouteWithContext,
  type ErrorComponentProps,
  HeadContent,
  Outlet,
  Scripts,
} from '@tanstack/react-router'
import { type ReactNode } from 'react'
import { AppShell } from '~/components/layout/app-shell'
import { Button } from '~/components/ui/button'
import { insecureContextBoot } from '~/lib/insecure-context'
import { themeBoot } from '~/lib/theme'
import appCss from '~/styles/app.css?url'

export const Route = createRootRouteWithContext<{
  queryClient: QueryClient
}>()({
  head: () => ({
    meta: [
      { charSet: 'utf-8' },
      { name: 'viewport', content: 'width=device-width, initial-scale=1' },
      { title: '--no workspace--' },
    ],
    links: [
      { rel: 'stylesheet', href: appCss },
      { rel: 'icon', href: '/favicon.svg', type: 'image/svg+xml' },
    ],
  }),
  component: RootComponent,
  errorComponent: RouteError,
  notFoundComponent: NotFound,
})

function RootComponent() {
  return (
    <RootDocument>
      <AppShell>
        <Outlet />
      </AppShell>
    </RootDocument>
  )
}

function RootDocument({ children }: { children: ReactNode }) {
  return (
    <html lang='en' suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: insecureContextBoot }} />
        <script dangerouslySetInnerHTML={{ __html: themeBoot }} />
        <HeadContent />
      </head>
      <body>
        {children}
        <Scripts />
      </body>
    </html>
  )
}

function NotFound() {
  return (
    <div className='grid h-dvh place-items-center bg-background text-muted-foreground'>
      <p className='text-ui'>Not found</p>
    </div>
  )
}

function RouteError({ error, reset }: ErrorComponentProps) {
  return (
    <div className='grid h-dvh place-items-center bg-background px-6 text-foreground'>
      <div className='max-w-sm text-center'>
        <p className='text-ui font-medium'>Something went wrong</p>
        <p className='mt-1 text-ui text-muted-foreground'>
          {error instanceof Error ? error.message : String(error)}
        </p>
        <Button variant='outline' size='sm' className='mt-4' onClick={reset}>
          Try again
        </Button>
      </div>
    </div>
  )
}
