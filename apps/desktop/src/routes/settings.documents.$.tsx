import { createFileRoute, redirect } from '@tanstack/react-router'

/** Retired: settings documents are now edited in Settings › Global settings / Workspace settings. Saved tabs and old links land there instead of 404ing. */
export const Route = createFileRoute('/settings/documents/$')({
  beforeLoad: () => { throw redirect({ to: '/settings/$section', params: { section: 'workspace' } }) },
})
