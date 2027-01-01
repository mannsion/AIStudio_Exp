import { Boxes } from 'lucide-react'
import type { ReactNode } from 'react'

export function StartupScreen({ title, description, children }: { title: string; description: string; children: ReactNode }) {
  return <div className="min-h-dvh w-full overflow-auto bg-background px-4 py-8 text-foreground sm:px-8 sm:py-12">
    <main className="w-full space-y-8">
      <header className="space-y-5">
        <p className="flex items-center gap-3 text-sm font-semibold uppercase tracking-widest text-primary"><span className="rounded-lg bg-primary/10 p-2"><Boxes className="size-5" /></span>AIStudio setup</p>
        <div><h1 className="font-serif text-3xl font-semibold tracking-tight sm:text-4xl">{title}</h1><p className="mt-3 max-w-3xl text-base leading-relaxed text-muted-foreground">{description}</p></div>
      </header>
      {children}
    </main>
  </div>
}
