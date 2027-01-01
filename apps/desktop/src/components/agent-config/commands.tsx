import { ListChecks } from 'lucide-react'
import type { ComponentType, ReactNode } from 'react'
import { PictureSetupDialog } from '~/components/picture-setup'
import { saveAgentOverrides } from '~/lib/agents/self-api'
import { uuidv7 } from '~/lib/ids'
import { AgentDialog } from './agent-dialog'
import { InspectDialog } from './inspect-dialog'
import { RulesDialog } from './rules-dialog'
import { SyspromptDialog } from './sysprompt-dialog'
import { ToolsDialog } from './tools-dialog'
import type { AgentConfigDialogProps, AgentConfigOptions, AgentPanelCommand, DialogProps, StandardAgentOptions, StandardPictureSetup } from './types'

/**
 * AgentPanel commands for the generic dialogs. A plugin builds them where it renders its panel, with the session's current
 * values; calling the factory again with newer values updates the same command (the dialog component is stable per agent,
 * session and command, so an open dialog keeps its state while the panel re-renders).
 */
type Slot = { value: unknown; Dialog: ComponentType<{ profileId: string } & DialogProps> }
const slots = new Map<string, Slot>()

/** A dialog component that stays the same for one agent, session and command, and draws the latest value it was given. */
function stableDialog<T>(key: string, value: T, render: (value: T, props: DialogProps) => ReactNode): Slot['Dialog'] {
  const slot = slots.get(key)
  if (slot) { slot.value = value; return slot.Dialog }
  const made: Slot = { value, Dialog: (props) => render(made.value as T, props) }
  slots.set(key, made)
  return made.Dialog
}

/** The latest value a stable dialog was given (the rules status reads it without a render of its own). */
function slotValue<T>(key: string): T | undefined {
  return slots.get(key)?.value as T | undefined
}

function dialogFor(name: string, options: AgentConfigOptions, Dialog: ComponentType<AgentConfigDialogProps>) {
  return stableDialog(`${name}:${options.profileId}:${options.subjectId}`, options, (value, props) => <Dialog options={value} open={props.open} onOpenChange={props.onOpenChange} />)
}

/** `/sysprompt`: view or override this session's rendered agent instructions. Needs `saveOverrides`. */
export function syspromptCommand(options: AgentConfigOptions): AgentPanelCommand {
  return { name: 'sysprompt', description: 'View or override this session\'s rendered agent instructions', Dialog: dialogFor('sysprompt', options, SyspromptDialog) }
}

/** `/tools`: turn tools off for this session (locked tools always stay on). Needs `saveOverrides`. */
export function toolsCommand(options: AgentConfigOptions): AgentPanelCommand {
  return { name: 'tools', description: 'Turn tools off for this session (locked tools always stay on)', Dialog: dialogFor('tools', options, ToolsDialog) }
}

/** `/inspect`: a read-only look at the agent's system prompt, State, docs and tools. */
export function inspectCommand(options: AgentConfigOptions): AgentPanelCommand {
  return { name: 'inspect', description: 'A read-only look at the agent\'s system prompt, State, docs and tools', Dialog: dialogFor('inspect', options, InspectDialog) }
}

/** `/agent`: how the agent is built (model, instructions by source, tools, this session's changes with Promote and Discard). */
export function agentCommand(options: StandardAgentOptions): AgentPanelCommand {
  const Dialog = stableDialog(`agent:${options.profileId}:${options.subjectId}`, options, (value, props) => <AgentDialog options={value} open={props.open} onOpenChange={props.onOpenChange} onChanged={value.onChanged} />)
  return { name: 'agent', description: 'How this agent is built: its model, its instructions by source, its tools and this session\'s changes', Dialog }
}

/** `/config` for a place's picture setup: the shared picture setup dialog over the levels the place resolves through. */
export function pictureConfigCommand(options: StandardAgentOptions, setup: StandardPictureSetup): AgentPanelCommand {
  const Dialog = stableDialog(`config:${options.profileId}:${options.subjectId}`, setup, (value, props) => <PictureSetupDialog
    open={props.open} onOpenChange={props.onOpenChange} title={value.title} description={value.description} levels={value.levels} here={value.here} value={value.value}
    onSave={async (next) => { await value.save(next); props.onOpenChange(false) }}
    pinned={value.pinned} groups={value.groups} hide={value.hide} scopes={value.scopes} onScope={value.onScope} />)
  return { name: 'config', description: 'Picture settings: what the pictures here are made with, each level setting only what it changes', Dialog }
}

/**
 * The standard commands every agent panel has, in order: `/config` (with a `configDialog` or a `pictureSetup`), `/agent`, `/inspect`,
 * `/tools` and `/sysprompt` (saved over the session's stored overrides), `/rules` and `/rule` (with `saveRules`). A plugin adds its own
 * commands around them.
 */
export function standardAgentCommands(options: StandardAgentOptions): AgentPanelCommand[] {
  const commands: AgentPanelCommand[] = []
  if (options.configDialog) {
    const { description, Dialog, Status } = options.configDialog
    // a dialog that ignores the panel's profile id takes the command's props as they are
    commands.push({ name: 'config', description, Dialog: Dialog as AgentPanelCommand['Dialog'], Status })
  } else if (options.pictureSetup) commands.push(pictureConfigCommand(options, options.pictureSetup))
  commands.push(agentCommand(options), inspectCommand(options))
  // /tools and /sysprompt save through the server over the session's stored overrides, so the agent's own section changes are kept
  const saving: StandardAgentOptions = {
    ...options,
    overrides: options.overrides ?? {},
    saveOverrides: async (next) => {
      await saveAgentOverrides({ data: { profileId: options.profileId, subjectId: options.subjectId, systemPrompt: next.systemPrompt ?? null, tools: next.tools ?? null } })
      options.onChanged?.()
    },
  }
  commands.push(toolsCommand(saving), syspromptCommand(saving))
  if (options.saveRules) commands.push(rulesCommand(options), ruleCommand(options))
  return commands
}

/** `/rules` opens the dialog, `/rules clear` clears the rules; with a one-line status under the model chip. Needs `options.saveRules`. */
export function rulesCommand(options: AgentConfigOptions, label = 'Rules'): AgentPanelCommand {
  const rules = options.rules ?? []
  const Status = ({ onOpen }: { profileId: string; onOpen: () => void }) => {
    const current = slotValue<AgentConfigOptions>(`rules:${options.profileId}:${options.subjectId}`)?.rules ?? rules
    return <button type="button" onClick={onOpen} title={current.length ? current.map((rule, index) => `${index + 1}. ${rule.text}`).join('\n') : 'Type /rule add … to add one.'} className="flex w-full items-center gap-2 border-b border-border px-3 py-1.5 text-left text-small hover:bg-muted/50">
      <ListChecks className="size-3.5 shrink-0 text-muted-foreground" />
      <span className="min-w-0 flex-1 truncate text-muted-foreground">{label} · {current.length ? current.map((rule) => rule.text).join(' · ') : 'none'}</span>
      <span className="shrink-0 font-mono text-[10px] text-primary">/rules</span>
    </button>
  }
  return {
    name: 'rules', description: 'This session\'s rules, highest priority first; "/rules clear" removes them all',
    Dialog: dialogFor('rules', options, (props) => <RulesDialog {...props} title={label} />),
    Status,
    run: (args) => {
      if (args.trim().toLowerCase() !== 'clear') return 'dialog'
      return options.saveRules?.([]) as Promise<void> | undefined
    },
  }
}

/** `/rule add <text>` adds one rule at the end (lowest priority) without opening the dialog. */
export function ruleCommand(options: AgentConfigOptions): AgentPanelCommand {
  return {
    name: 'rule', description: 'Add one rule: "/rule add always keep hands out of frame"',
    run: (args) => {
      const match = /^add\s+(.+)$/is.exec(args.trim())
      const text = match?.[1]?.trim()
      // anything but "add <text>" puts the command's form in the composer to finish (it has no dialog of its own)
      if (!text) return { prefill: '/rule add ' }
      const current = slotValue<AgentConfigOptions>(`rules:${options.profileId}:${options.subjectId}`)?.rules ?? options.rules ?? []
      return options.saveRules?.([...current, { id: uuidv7(), text }]).then(() => undefined)
    },
  }
}
