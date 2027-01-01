import { createFileRoute } from '@tanstack/react-router'

/** "/": nothing open; the center stays empty until a section opens something. */
export const Route = createFileRoute('/')({
  component: () => null,
})
