/**
 * One part of a screen that throws stops alone: it shows what failed (its label and the error's message), where in the tree (the
 * component stack, a few names), and Retry, which draws it again; the error is logged to the console with the whole stack. The rest of
 * the screen stays up. `variant="page"` is the centred box a view shows (`ErrorLine variant="page"`); `banner` is the strip for a
 * rail, a toolbar or one row. A new `resetKey` (the item the part shows changed) draws it again too.
 */
import { Component, type ErrorInfo, type ReactNode } from 'react'
import { ErrorLine } from '~/components/ui/alert'
import { errorMessage } from '~/lib/format'
import { cn } from '~/lib/utils'

/** The few innermost component names of a React component stack ("ShotBlock ‹ SceneBlock ‹ ScriptView"), or null when it names none. */
export function componentStackSummary(stack: string | null | undefined, most = 4): string | null {
  if (!stack) return null
  const names: string[] = []
  for (const line of stack.split('\n')) {
    // Chrome: "    at ShotBlock (http://…)"; Firefox and Safari: "ShotBlock@http://…"
    const name = /^\s*at ([\w$.]+)/.exec(line)?.[1] ?? /^\s*([\w$.]+)@/.exec(line)?.[1] ?? null
    if (!name || /^[a-z]/.test(name) || names[names.length - 1] === name) continue
    names.push(name)
    if (names.length >= most) break
  }
  return names.length ? names.join(' ‹ ') : null
}

type Props = {
  /** what the part is called in the message ("Script", "Outline") */
  label: string
  children: ReactNode
  variant?: 'page' | 'banner'
  /** when it changes, a failed part is drawn again */
  resetKey?: unknown
  className?: string
}

type State = { error: unknown; failed: boolean; where: string | null }

const CLEAR: State = { error: null, failed: false, where: null }

export class ErrorBoundary extends Component<Props, State> {
  state: State = CLEAR

  static getDerivedStateFromError(error: unknown): Partial<State> {
    return { error, failed: true }
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    console.error(`[${this.props.label}] stopped`, error, info.componentStack)
    this.setState({ where: componentStackSummary(info.componentStack) })
  }

  componentDidUpdate(previous: Props) {
    if (this.state.failed && previous.resetKey !== this.props.resetKey) this.setState(CLEAR)
  }

  retry = () => this.setState(CLEAR)

  render() {
    if (!this.state.failed) return this.props.children
    const variant = this.props.variant ?? 'page'
    const message = `${this.props.label} stopped: ${errorMessage(this.state.error)}`
    return <div className={cn(variant === 'banner' && 'p-1.5', this.props.className)}>
      <ErrorLine variant={variant} message={message} onRetry={this.retry} />
      {this.state.where
        ? <p className={cn('text-[11px] break-words text-muted-foreground', variant === 'page' ? '-mt-6 px-8 text-center' : 'mt-1 px-1')}>In {this.state.where}</p>
        : null}
    </div>
  }
}
